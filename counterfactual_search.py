"""
counterfactual_search.py

Upgrades the counterfactual generator from fixed-magnitude perturbations
(sensitivity analysis: "what happens under THIS edit") to true minimal
counterfactuals (Wachter et al. 2017 framing: "what is the SMALLEST edit
that changes the prediction"). For each operator, binary-searches over a
continuous magnitude m to find the minimal m* such that the perturbed
prediction differs meaningfully (Dice below VALIDITY_THRESHOLD) from the
original.

This is a SEARCH-based (derivative-free / black-box) optimization, not
gradient-based -- it works uniformly across differentiable and
non-differentiable operators (median filtering, inpainting) without
needing a differentiable proxy for each.

PROMPT-SHIFT is a special case: a single fixed direction (the original
implementation always shifted diagonally) risks either overestimating or
underestimating true prompt sensitivity, since the model's stability to
prompt perturbation can plausibly differ by direction. This version
searches all 8 compass directions independently and reports the minimum
m* across them (the most fragile direction), via
search_minimal_counterfactual_multidirectional().

Cost: ~8 bisection evaluations per operator per direction. For the 5
single-direction operators this is unchanged (~8 evaluations each). For
prompt-shift, multi-directional search costs ~8x more (~64 evaluations
instead of ~8) since all 8 directions are searched independently.
"""
from dataclasses import dataclass
from typing import Callable, Optional, Tuple, Dict

import torch
import torch.nn.functional as F

from perturbation_ops import (
    op_increase_contrast, op_reduce_speckle_noise, op_smooth_boundary,
    op_change_lesion_size, op_remove_shadow, op_prompt_shift,
    PROMPT_SHIFT_DIRECTIONS,
)


VALIDITY_THRESHOLD = 0.9   # Dice(original, perturbed) below this = "prediction changed"
MAX_BISECTION_ITERS = 8

# Search ranges per operator -- the "natural units" of each operator's
# own parameter, EXCEPT speckle/shadow which are blend fractions in [0,1].
SEARCH_RANGES = {
    "increase_contrast": (0.0, 1.8),      # contrast gain delta
    "reduce_speckle_noise": (0.0, 1.0),   # blend fraction toward ksize=9 full reduction
    "smooth_boundary": (0.0, 18.0),       # Gaussian sigma
    "change_lesion_size": (0.0, 0.4),     # shrink magnitude; scale = 1 - m
    "remove_shadow": (0.0, 1.0),          # blend fraction toward full inpainting
    "prompt_shift": (0.0, 60.0),          # pixels, per direction
}


def dice_between_probs(prob_a: torch.Tensor, prob_b: torch.Tensor, thresh: float = 0.5) -> float:
    a = (prob_a > thresh).float()
    b = (prob_b > thresh).float()
    inter = (a * b).sum()
    union = a.sum() + b.sum()
    if union.item() == 0:
        return 1.0  # both empty -- treat as identical, not a change
    return (2 * inter / union).item()


def _apply_with_magnitude(
    op_name: str, image: torch.Tensor, box: torch.Tensor, mask: torch.Tensor, m: float,
    direction: Tuple[float, float] = (0.7071, 0.7071),
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Returns (edited_image, edited_box) for magnitude m in the operator's
    own search range. `direction` is only used by prompt_shift; ignored
    by all other operators."""
    if op_name == "increase_contrast":
        return op_increase_contrast(image, delta=m), box

    elif op_name == "reduce_speckle_noise":
        full = op_reduce_speckle_noise(image, ksize=9)
        blended = (1 - m) * image + m * full
        return blended, box

    elif op_name == "smooth_boundary":
        return op_smooth_boundary(image, mask, sigma=max(m, 1e-3)), box

    elif op_name == "change_lesion_size":
        scale = 1.0 - m  # shrink direction; m=0 -> scale=1 (no change)
        return op_change_lesion_size(image, mask, scale=max(scale, 0.1)), box

    elif op_name == "remove_shadow":
        full = op_remove_shadow(image, mask, radius=15)
        blended = (1 - m) * image + m * full
        return blended, box

    elif op_name == "prompt_shift":
        return image, op_prompt_shift(box, pixels=m, direction=direction)

    else:
        raise ValueError(op_name)


@dataclass
class CounterfactualSearchResult:
    op_name: str
    minimal_magnitude: Optional[float]   # None if validity never reached within search range
    max_range: float
    normalized_fragility: float          # 1 - minimal_magnitude/max_range; higher = more fragile
    dice_at_minimal: Optional[float]
    edited_image: Optional[torch.Tensor]
    edited_box: Optional[torch.Tensor]
    final_prob: torch.Tensor
    reached_validity: bool
    direction: Optional[str] = None      # only set for prompt_shift multi-directional search


def _robust_first_crossing_search(
    apply_fn: Callable[[float], Tuple[torch.Tensor, torch.Tensor]],
    lo: float, hi: float,
    original_prob: torch.Tensor,
    segment_fn: Callable[..., torch.Tensor],
    validity_threshold: float,
    n_scan_points: int = 15,
) -> Tuple[Optional[float], float, torch.Tensor, torch.Tensor, torch.Tensor, bool]:
    """Finds the TRUE minimal m* by first coarsely scanning the full range
    to bracket the FIRST threshold crossing, then refining with local
    bisection only within that small bracket. This only assumes
    monotonicity locally (within one scan step), not globally across the
    whole range -- global bisection can converge to a later crossing
    instead of the first one when the response is non-monotonic (measured
    empirically for change_lesion_size: ~18% of cases affected; see
    validate_search_monotonicity.py). Costs ~n_scan_points + a few local
    bisection evaluations, more than plain bisection's ~8, but still far
    cheaper than a full dense grid."""

    def validity(m: float):
        edited_image, edited_box = apply_fn(m)
        prob = segment_fn(edited_image, edited_box)
        dice = dice_between_probs(original_prob, prob)
        return dice < validity_threshold, dice, edited_image, edited_box, prob

    scan_points = [lo + i * (hi - lo) / (n_scan_points - 1) for i in range(n_scan_points)]
    scan_results = [validity(m) for m in scan_points]

    first_crossing_idx = None
    for i, (is_valid, *_rest) in enumerate(scan_results):
        if is_valid:
            first_crossing_idx = i
            break

    if first_crossing_idx is None:
        # never crosses even at the coarse scan resolution -- not reached
        _, dice_hi, img_hi, box_hi, prob_hi = scan_results[-1]
        return None, dice_hi, img_hi, box_hi, prob_hi, False

    if first_crossing_idx == 0:
        # already valid at m=lo (degenerate, but handle it)
        _, dice, img, box, prob = scan_results[0]
        return scan_points[0], dice, img, box, prob, True

    # local bisection strictly within [scan_points[idx-1], scan_points[idx]] --
    # this bracket is only ~ (hi-lo)/(n_scan_points-1) wide, so any
    # non-monotonicity OUTSIDE this narrow bracket can no longer confuse
    # the result the way it could with global bisection.
    local_lo, local_hi = scan_points[first_crossing_idx - 1], scan_points[first_crossing_idx]
    best_m, best_dice, best_img, best_box, best_prob = (
        scan_points[first_crossing_idx], *scan_results[first_crossing_idx][1:]
    )
    for _ in range(MAX_BISECTION_ITERS):
        mid = (local_lo + local_hi) / 2
        is_valid, dice_mid, img_mid, box_mid, prob_mid = validity(mid)
        if is_valid:
            local_hi = mid
            best_m, best_dice, best_img, best_box, best_prob = mid, dice_mid, img_mid, box_mid, prob_mid
        else:
            local_lo = mid

    return best_m, best_dice, best_img, best_box, best_prob, True


def _bisection_search(
    apply_fn: Callable[[float], Tuple[torch.Tensor, torch.Tensor]],
    lo: float, hi: float,
    original_prob: torch.Tensor,
    segment_fn: Callable[..., torch.Tensor],
    validity_threshold: float,
) -> Tuple[Optional[float], float, torch.Tensor, torch.Tensor, torch.Tensor, bool]:
    """Generic bisection core, independent of which operator/direction
    apply_fn represents. Returns (m*, dice_at_m*, edited_image, edited_box,
    final_prob, reached_validity)."""

    def validity(m: float):
        edited_image, edited_box = apply_fn(m)
        prob = segment_fn(edited_image, edited_box)
        dice = dice_between_probs(original_prob, prob)
        return dice < validity_threshold, dice, edited_image, edited_box, prob

    reached, dice_hi, img_hi, box_hi, prob_hi = validity(hi)
    if not reached:
        return None, dice_hi, img_hi, box_hi, prob_hi, False

    best_m, best_dice, best_img, best_box, best_prob = hi, dice_hi, img_hi, box_hi, prob_hi
    for _ in range(MAX_BISECTION_ITERS):
        mid = (lo + hi) / 2
        is_valid, dice_mid, img_mid, box_mid, prob_mid = validity(mid)
        if is_valid:
            hi = mid
            best_m, best_dice, best_img, best_box, best_prob = mid, dice_mid, img_mid, box_mid, prob_mid
        else:
            lo = mid

    return best_m, best_dice, best_img, best_box, best_prob, True


# Operators confirmed to need the robust (forward-scan + local bisection)
# search based on validate_search_monotonicity.py's empirical results:
# change_lesion_size had only 82.3% bisection/dense-grid agreement (a real
# problem), smooth_boundary and increase_contrast showed non-monotonic
# curves too (0.0% and 1.3% fully monotonic respectively) even though
# their few "found" cases happened to already agree -- upgrading them
# costs little given how rarely they're evaluated. reduce_speckle_noise,
# remove_shadow, and prompt_shift showed 100% bisection/grid agreement and
# are left on the cheaper standard bisection.
OPERATORS_REQUIRING_ROBUST_SEARCH = {"change_lesion_size", "smooth_boundary", "increase_contrast"}


def search_minimal_counterfactual(
    op_name: str,
    image: torch.Tensor,
    box: torch.Tensor,
    predicted_mask: torch.Tensor,
    original_prob: torch.Tensor,
    segment_fn: Callable[..., torch.Tensor],
    validity_threshold: float = VALIDITY_THRESHOLD,
) -> CounterfactualSearchResult:
    """segment_fn(image, box) -> prob map (1,1,H,W). For prompt_shift, use
    search_minimal_counterfactual_multidirectional() instead -- this
    single-direction version is kept for the other 5 operators and for
    backward compatibility."""
    lo, hi = SEARCH_RANGES[op_name]
    apply_fn = lambda m: _apply_with_magnitude(op_name, image, box, predicted_mask, m)

    if op_name in OPERATORS_REQUIRING_ROBUST_SEARCH:
        m_star, dice, edited_image, edited_box, final_prob, reached = _robust_first_crossing_search(
            apply_fn, lo, hi, original_prob, segment_fn, validity_threshold
        )
    else:
        m_star, dice, edited_image, edited_box, final_prob, reached = _bisection_search(
            apply_fn, lo, hi, original_prob, segment_fn, validity_threshold
        )

    if not reached:
        return CounterfactualSearchResult(
            op_name=op_name, minimal_magnitude=None, max_range=hi,
            normalized_fragility=0.0, dice_at_minimal=dice,
            edited_image=edited_image if op_name != "prompt_shift" else None,
            edited_box=edited_box, final_prob=final_prob, reached_validity=False,
        )

    fragility = 1.0 - (m_star / hi) if hi > 0 else 0.0
    return CounterfactualSearchResult(
        op_name=op_name, minimal_magnitude=m_star, max_range=hi,
        normalized_fragility=fragility, dice_at_minimal=dice,
        edited_image=edited_image if op_name != "prompt_shift" else None,
        edited_box=edited_box, final_prob=final_prob, reached_validity=True,
    )


def search_minimal_counterfactual_multidirectional(
    image: torch.Tensor,
    box: torch.Tensor,
    predicted_mask: torch.Tensor,
    original_prob: torch.Tensor,
    segment_fn: Callable[..., torch.Tensor],
    validity_threshold: float = VALIDITY_THRESHOLD,
) -> CounterfactualSearchResult:
    """Prompt-shift specific: searches all 8 compass directions
    independently and returns the result for whichever direction needed
    the SMALLEST magnitude to reach validity (the most fragile direction).
    If no direction reaches validity within range, returns not-reached
    using the direction that got numerically closest (lowest Dice at max
    magnitude), for diagnostic purposes."""
    lo, hi = SEARCH_RANGES["prompt_shift"]

    per_direction_results: Dict[str, dict] = {}
    for dir_name, direction in PROMPT_SHIFT_DIRECTIONS.items():
        apply_fn = lambda m, d=direction: _apply_with_magnitude(
            "prompt_shift", image, box, predicted_mask, m, direction=d
        )
        m_star, dice, edited_image, edited_box, final_prob, reached = _bisection_search(
            apply_fn, lo, hi, original_prob, segment_fn, validity_threshold
        )
        per_direction_results[dir_name] = {
            "m_star": m_star, "dice": dice, "edited_image": edited_image,
            "edited_box": edited_box, "final_prob": final_prob, "reached": reached,
        }

    reached_dirs = {k: v for k, v in per_direction_results.items() if v["reached"]}

    if not reached_dirs:
        closest_dir = min(per_direction_results, key=lambda k: per_direction_results[k]["dice"])
        r = per_direction_results[closest_dir]
        return CounterfactualSearchResult(
            op_name="prompt_shift", minimal_magnitude=None, max_range=hi,
            normalized_fragility=0.0, dice_at_minimal=r["dice"],
            edited_image=None, edited_box=r["edited_box"], final_prob=r["final_prob"],
            reached_validity=False, direction=closest_dir,
        )

    best_dir = min(reached_dirs, key=lambda k: reached_dirs[k]["m_star"])
    r = reached_dirs[best_dir]
    fragility = 1.0 - (r["m_star"] / hi) if hi > 0 else 0.0
    return CounterfactualSearchResult(
        op_name="prompt_shift", minimal_magnitude=r["m_star"], max_range=hi,
        normalized_fragility=fragility, dice_at_minimal=r["dice"],
        edited_image=None, edited_box=r["edited_box"], final_prob=r["final_prob"],
        reached_validity=True, direction=best_dir,
    )
