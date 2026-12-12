"""Предобработка монохромного растра: нормализация яркости, подавление бликов и бинаризация."""

from __future__ import annotations

import cv2
import numpy as np


class RasterPreprocessor:
    """Нормализация яркости, подавление бликов/полос развёртки и бинаризация растра."""

    def __init__(self):
        self.close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))

    def to_green_enhanced(self, canonical_bgr: np.ndarray) -> np.ndarray:
        b, g, r = cv2.split(canonical_bgr.astype(np.float32))
        clean = np.clip(g - 0.25 * (r + b) + 0.35 * g, 0, 255).astype(np.uint8)
        return cv2.medianBlur(clean, 3)

    def binarize_roi(self, gray_roi: np.ndarray) -> np.ndarray:
        if gray_roi.size == 0:
            return np.zeros_like(gray_roi, dtype=np.uint8)
        if float(np.percentile(gray_roi, 98)) < 55.0:
            return np.zeros_like(gray_roi, dtype=np.uint8)
        otsu_thr, _ = cv2.threshold(gray_roi, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        thr = max(float(otsu_thr), 50.0)
        bw = (gray_roi > thr).astype(np.uint8) * 255
        return cv2.morphologyEx(bw, cv2.MORPH_CLOSE, self.close_kernel)
