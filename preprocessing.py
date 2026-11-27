"""
preprocessing.py

Block 1 of the architecture diagram: speckle-noise reduction, intensity
normalization, contrast normalization, resize to 1024x1024.

This did NOT exist anywhere in the codebase before -- train_lsam_full.py
and all evaluate_* scripts only did cv2.resize() + SAM's own internal
mean/std normalization (sam.preprocess). Adding this module is necessary
to match the diagram, but it changes the input distribution the frozen
SAM encoder and the trained adapter/decoder see.

>>> THIS MEANS lsam_full_best.pth WAS NOT TRAINED WITH THIS PREPROCESSING. <<<
Using it at inference time only (without retraining) will silently shift
segmentation quality in an unpredictable direction. See
train_lsam_full_v2.py for a fine-tuning script that continues training
from the existing checkpoint WITH this preprocessing applied, so the
adapter and decoder can adapt to the new input distribution.
"""
import cv2
import numpy as np


def reduce_speckle_noise(image_rgb: np.ndarray, ksize: int = 5) -> np.ndarray:
    """Per-channel median filter. Ultrasound speckle is high-frequency
    multiplicative noise; median filtering is a standard, cheap baseline
    that preserves edges better than a Gaussian blur would."""
    out = np.empty_like(image_rgb)
    for c in range(image_rgb.shape[2]):
        out[:, :, c] = cv2.medianBlur(image_rgb[:, :, c], ksize)
    return out


def normalize_intensity(image_rgb: np.ndarray) -> np.ndarray:
    """Per-image min-max stretch to [0, 255], computed jointly across
    channels so relative brightness between channels is preserved (matters
    less here since BUS images are grayscale-in-RGB, but keeps the
    operation well-defined for any input)."""
    img = image_rgb.astype(np.float32)
    lo, hi = img.min(), img.max()
    if hi - lo < 1e-6:
        return np.zeros_like(image_rgb)
    img = (img - lo) / (hi - lo) * 255.0
    return img.astype(np.uint8)


def normalize_contrast(image_rgb: np.ndarray, clip_limit: float = 2.0, tile_grid_size=(8, 8)) -> np.ndarray:
    """CLAHE per channel. CLAHE operates on single-channel images, so we
    apply it independently to each of the 3 channels (fine for BUS images,
    which are grayscale content replicated across R/G/B)."""
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    out = np.empty_like(image_rgb)
    for c in range(image_rgb.shape[2]):
        out[:, :, c] = clahe.apply(image_rgb[:, :, c])
    return out


def preprocess_pipeline(
    image_rgb: np.ndarray,
    target_size: int = 1024,
    do_speckle: bool = True,
    do_intensity: bool = True,
    do_contrast: bool = True,
) -> np.ndarray:
    """Full Block-1 pipeline. Input: HxWx3 uint8 RGB (as produced by
    cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB), matching every
    other script in this project). Output: target_size x target_size x 3
    uint8 RGB, ready for the same torch.tensor(...).permute(2,0,1) step
    used everywhere else."""
    img = image_rgb
    if do_speckle:
        img = reduce_speckle_noise(img)
    if do_intensity:
        img = normalize_intensity(img)
    if do_contrast:
        img = normalize_contrast(img)
    img = cv2.resize(img, (target_size, target_size), interpolation=cv2.INTER_LINEAR)
    return img
