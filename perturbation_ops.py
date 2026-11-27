"""
perturbation_ops.py

The 6 primitive counterfactual perturbation operators, extracted into a
standalone leaf module (no dependencies on counterfactual_explain_lsam.py
or counterfactual_search.py) so both the fixed-magnitude explanation
script and the minimal-counterfactual search module can import these
without a circular import.

Operate on the 1024x1024 RGB float image, BEFORE sam.preprocess (i.e. on
the same tensor fed into segment()), so they edit exactly what the
diagram calls "the image" rather than SAM's internal normalized copy.
"""
import cv2
import numpy as np
import torch
import torch.nn.functional as F


def op_increase_contrast(image, delta=0.2):
    mean = image.mean(dim=(2, 3), keepdim=True)
    return torch.clamp(mean + (1.0 + delta) * (image - mean), 0.0, 255.0)


def op_reduce_speckle_noise(image, ksize=5):
    b, c, h, w = image.shape
    out = torch.empty_like(image)
    imgs_np = image.detach().cpu().numpy().astype(np.uint8)
    for i in range(b):
        for ch in range(c):
            filtered = cv2.medianBlur(imgs_np[i, ch], ksize)
            out[i, ch] = torch.from_numpy(filtered.astype(np.float32))
    return out.to(image.device)


def _boundary_band_from_mask(mask, dilation_px=6):
    kernel = torch.ones(1, 1, dilation_px * 2 + 1, dilation_px * 2 + 1, device=mask.device)
    dilated = (F.conv2d(mask, kernel, padding=dilation_px) > 0).float()
    eroded = (F.conv2d(1 - mask, kernel, padding=dilation_px) == 0).float()
    return dilated * (1 - eroded)


def _gaussian_blur(image, sigma):
    ksize = max(3, int(2 * round(3 * sigma) + 1))
    channels = image.shape[1]
    coords = torch.arange(ksize, dtype=torch.float32, device=image.device) - ksize // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = (g / g.sum())
    kx = g.view(1, 1, 1, ksize).repeat(channels, 1, 1, 1)
    ky = g.view(1, 1, ksize, 1).repeat(channels, 1, 1, 1)
    pad = ksize // 2
    out = F.conv2d(image, kx, padding=(0, pad), groups=channels)
    out = F.conv2d(out, ky, padding=(pad, 0), groups=channels)
    return out


def op_smooth_boundary(image, mask_1024, sigma=2.0):
    band = _boundary_band_from_mask(mask_1024, dilation_px=6)
    blurred = _gaussian_blur(image, sigma)
    return image * (1 - band) + blurred * band


def op_change_lesion_size(image, mask_1024, scale=1.1):
    b, c, h, w = image.shape
    out = image.clone()
    m = mask_1024[0, 0]
    ys, xs = torch.where(m > 0.5)
    if len(ys) == 0:
        return out
    y0, y1 = ys.min().item(), ys.max().item()
    x0, x1 = xs.min().item(), xs.max().item()
    pad = int(0.2 * max(y1 - y0, x1 - x0, 1))
    y0, y1 = max(0, y0 - pad), min(h, y1 + pad)
    x0, x1 = max(0, x0 - pad), min(w, x1 + pad)
    patch = image[:, :, y0:y1, x0:x1]
    new_h, new_w = max(int((y1 - y0) * scale), 1), max(int((x1 - x0) * scale), 1)
    resized = F.interpolate(patch, size=(new_h, new_w), mode="bilinear", align_corners=False)
    th, tw = y1 - y0, x1 - x0
    rh, rw = resized.shape[-2:]
    if rh >= th and rw >= tw:
        top, left = (rh - th) // 2, (rw - tw) // 2
        resized = resized[:, :, top:top + th, left:left + tw]
    else:
        ph, pw = max(th - rh, 0), max(tw - rw, 0)
        resized = F.pad(
            resized, [pw // 2, pw - pw // 2, ph // 2, ph - ph // 2], mode="replicate"
        )[:, :, :th, :tw]
    out[:, :, y0:y1, x0:x1] = resized
    return out


def op_remove_shadow(image, mask_1024, radius=15):
    b, c, h, w = image.shape
    m = mask_1024[0, 0]
    ys, xs = torch.where(m > 0.5)
    if len(ys) == 0:
        return image
    y1 = ys.max().item()
    x0, x1 = xs.min().item(), xs.max().item()
    shadow_mask = np.zeros((h, w), dtype=np.uint8)
    shadow_mask[y1:h, x0:x1] = 255
    out = torch.empty_like(image)
    imgs_np = image.detach().cpu().numpy().astype(np.uint8)
    for ch in range(c):
        inpainted = cv2.inpaint(imgs_np[0, ch], shadow_mask, radius, cv2.INPAINT_TELEA)
        out[0, ch] = torch.from_numpy(inpainted.astype(np.float32))
    return out.to(image.device)


def op_prompt_shift(box_tensor, pixels=20, direction=(0.7071, 0.7071)):
    """direction: (dx, dy) unit vector; default matches the original fixed
    diagonal behavior for backward compatibility. The box is translated
    (not resized) by `pixels` along this direction: both x-coordinates
    shift by pixels*dx, both y-coordinates by pixels*dy."""
    dx, dy = direction
    shift = torch.tensor(
        [pixels * dx, pixels * dy, pixels * dx, pixels * dy],
        device=box_tensor.device, dtype=box_tensor.dtype
    )
    return box_tensor + shift


# 8 compass directions for multi-directional prompt-shift search, unit vectors.
PROMPT_SHIFT_DIRECTIONS = {
    "right": (1.0, 0.0), "left": (-1.0, 0.0),
    "down": (0.0, 1.0), "up": (0.0, -1.0),
    "down_right": (0.7071, 0.7071), "down_left": (-0.7071, 0.7071),
    "up_right": (0.7071, -0.7071), "up_left": (-0.7071, -0.7071),
}
