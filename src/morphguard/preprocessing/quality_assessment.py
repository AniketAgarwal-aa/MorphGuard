"""Scale-normalized image quality assessment for MorphGuard V4."""
from __future__ import annotations

import math
import cv2
import numpy as np


def compute_quality_vector(rgb: np.ndarray, crop_rgb: np.ndarray | None = None) -> np.ndarray:
    """Return a 4-dim normalized quality feature vector:
    [log1p(blur_var)/10, brightness/255, contrast/128, min(orig_dim, 1024)/1024].
    """
    h, w = rgb.shape[:2]
    target = crop_rgb if crop_rgb is not None else rgb
    gray = cv2.cvtColor(target, cv2.COLOR_RGB2GRAY)
    blur_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(np.mean(gray))
    contrast = float(np.std(gray))
    min_dim = float(min(h, w))

    return np.array(
        [
            min(1.0, math.log1p(max(0.0, blur_var)) / 10.0),
            min(1.0, max(0.0, brightness / 255.0)),
            min(1.0, max(0.0, contrast / 128.0)),
            min(1.0, max(0.0, min_dim / 1024.0)),
        ],
        dtype=np.float32,
    )
