"""Adaptive face preprocessing for V4 experimental models.

Preserves FacePreprocessor untouched for canonical 21-model parity, while
adding a fallback Haar sensitivity pass for low-resolution/casual portraits
and returning a scale-normalized quality feature vector.
"""
from __future__ import annotations

from pathlib import Path
from typing import Tuple

import cv2
import numpy as np

from .pipeline import FacePreprocessor
from .quality_assessment import compute_quality_vector


class AdaptiveFacePreprocessor(FacePreprocessor):
    """Adaptive preprocessor with multi-pass Haar detection fallback."""

    def detect_with_fallback(self, rgb: np.ndarray) -> list[tuple[int, int, int, int]]:
        faces = self.detect(rgb)
        if faces:
            return faces
        # Fallback pass with relaxed minNeighbors and smaller minSize for low-res photos
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        raw = self.cascade.detectMultiScale(
            gray,
            scaleFactor=1.05,
            minNeighbors=3,
            minSize=(24, 24),
        )
        if len(raw) == 0:
            return []
        boxes = [(int(x), int(y), int(w), int(h)) for (x, y, w, h) in raw]
        boxes.sort(key=lambda b: b[2] * b[3], reverse=True)
        return boxes

    def preprocess_v4(self, source: str | Path | object) -> Tuple[np.ndarray, np.ndarray, tuple[int, int, int, int]] | None:
        rgb = self.load(source)
        faces = self.detect_with_fallback(rgb)
        if not faces:
            return None
        box = faces[0]
        crop = self.transform(rgb, box)
        q_vec = compute_quality_vector(rgb, crop)
        return crop, q_vec, box
