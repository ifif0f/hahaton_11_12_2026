
from __future__ import annotations

from typing import List, Optional, Tuple

import cv2
import numpy as np


class PanelDetector:
    """Находит индикатор ПУ-13, отсекает ложные кадры, выпрямляет (±15°) и определяет тип экрана."""

    def __init__(self, canonical_size: Tuple[int, int] = (880, 228), max_rotation_deg: float = 18.0):
        self.can_w, self.can_h = canonical_size
        self.max_rotation_deg = max_rotation_deg

    @staticmethod
    def _order_quad(pts: np.ndarray) -> np.ndarray:
        pts = pts[np.argsort(pts[:, 1])]
        top = pts[:2][np.argsort(pts[:2, 0])]
        bot = pts[2:][np.argsort(pts[2:, 0])]
        return np.array([top[0], top[1], bot[1], bot[0]], dtype=np.float32)

    @staticmethod
    def green_mask(bgr: np.ndarray) -> np.ndarray:
        b, g, r = cv2.split(bgr.astype(np.float32))
        green_dom = g - 0.5 * (r + b)
        mask = (green_dom > 18.0) & (g > 45.0)
        return mask.astype(np.uint8) * 255

    @staticmethod
    def _find_thin_horizontal_lines(row_ratio: np.ndarray, threshold: float = 0.55) -> List[Tuple[float, int]]:
        active = row_ratio >= threshold
        lines: List[Tuple[float, int]] = []
        in_run = False
        start = 0
        for y, flag in enumerate(active):
            if flag and not in_run:
                start = y
                in_run = True
            elif not flag and in_run:
                thickness = y - start
                if 1 <= thickness <= 9:
                    lines.append(((start + y - 1) / 2.0, thickness))
                in_run = False
        if in_run:
            thickness = len(active) - start
            if 1 <= thickness <= 9:
                lines.append(((start + len(active) - 1) / 2.0, thickness))
        return lines

    def _align_and_classify(self, screen_bgr: np.ndarray) -> Tuple[np.ndarray, str, str]:
        h, w = screen_bgr.shape[:2]
        gmask = self.green_mask(screen_bgr)
        row_ratio = (gmask > 0).sum(axis=1) / float(w)

        lines = self._find_thin_horizontal_lines(row_ratio, threshold=0.55)
        top_lines = [y for y, _ in lines if h * 0.10 <= y <= h * 0.36]
        bot_lines = [y for y, _ in lines if h * 0.64 <= y <= h * 0.92]

        col_sum = (gmask > 0).sum(axis=0)
        active_xs = np.where(col_sum >= 3)[0]
        x_left = float(active_xs[0]) if len(active_xs) >= 20 else 0.0
        x_right = float(active_xs[-1]) if len(active_xs) >= 20 else float(w - 1)

        if top_lines and bot_lines:
            y_top, y_bot = top_lines[0], bot_lines[-1]
            src_pts = np.array(
                [[x_left, y_top], [x_right, y_top], [x_right, y_bot], [x_left, y_bot]],
                dtype=np.float32,
            )
            dst_pts = np.array(
                [[12.0, 50.0], [860.0, 50.0], [860.0, 178.0], [12.0, 178.0]],
                dtype=np.float32,
            )
            M = cv2.getPerspectiveTransform(src_pts, dst_pts)
            aligned = cv2.warpPerspective(
                screen_bgr, M, (self.can_w, self.can_h), borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0)
            )
            return aligned, "DATA_SCREEN", "ok_aligned_data"

        if top_lines and not bot_lines:
            y_top = top_lines[0]
            src_pts = np.array(
                [[x_left, y_top], [x_right, y_top], [x_right, float(h - 1)], [x_left, float(h - 1)]],
                dtype=np.float32,
            )
            dst_pts = np.array(
                [[12.0, 50.0], [860.0, 50.0], [860.0, float(self.can_h - 1)], [12.0, float(self.can_h - 1)]],
                dtype=np.float32,
            )
            M = cv2.getPerspectiveTransform(src_pts, dst_pts)
            aligned = cv2.warpPerspective(
                screen_bgr, M, (self.can_w, self.can_h), borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0)
            )
            return aligned, "SUBMENU", "ok_aligned_submenu"

        aligned = cv2.resize(screen_bgr, (self.can_w, self.can_h), interpolation=cv2.INTER_AREA)
        return aligned, "MAIN_MENU", "ok_main_menu"

    def detect_and_warp(self, bgr: np.ndarray) -> Tuple[Optional[np.ndarray], str, str]:
        if bgr is None or bgr.size == 0:
            return None, "NONE", "Пустой кадр"

        h, w = bgr.shape[:2]
        gmask = self.green_mask(bgr)
        green_ratio = float(np.count_nonzero(gmask)) / float(h * w)

        if green_ratio < 0.004:
            return None, "NONE", "Индикатор не обнаружен (нет зелёного свечения матрицы)"

        aspect = w / float(h)
        dark_ratio = float(np.count_nonzero(bgr[:, :, 1] < 70)) / float(h * w)
        if 2.6 <= aspect <= 4.8 and dark_ratio > 0.35 and green_ratio >= 0.03:
            aligned, screen_type, msg = self._align_and_classify(bgr)
            return aligned, screen_type, msg

        k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 15))
        clustered = cv2.morphologyEx(gmask, cv2.MORPH_CLOSE, k_close)
        contours, _ = cv2.findContours(clustered, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None, "NONE", "Индикатор не обнаружен (контуры не найдены)"

        areas = [cv2.contourArea(c) for c in contours]
        max_area = max(areas)
        pts_list = [c for c, a in zip(contours, areas) if a >= max(max_area * 0.12, 80.0)]
        all_pts = np.vstack(pts_list)

        rect = cv2.minAreaRect(all_pts)
        (cx, cy), (rw, rh), raw_angle = rect

        if rw < rh:
            long_side, short_side = rh, rw
            angle = raw_angle + 90.0
            exp_size = (rw * 1.12, rh * 1.05)
        else:
            long_side, short_side = rw, rh
            angle = raw_angle
            exp_size = (rw * 1.05, rh * 1.12)

        while angle > 45.0:
            angle -= 90.0
        while angle < -45.0:
            angle += 90.0

        if short_side < 25 or long_side < 100:
            return None, "NONE", "Индикатор не обнаружен (слишком малая область)"

        box_aspect = long_side / float(short_side)
        if not (2.4 <= box_aspect <= 5.4):
            return None, "NONE", f"Индикатор не обнаружен (некорректные пропорции: {box_aspect:.2f})"

        if abs(angle) > self.max_rotation_deg:
            return None, "NONE", f"Угол поворота {angle:.1f}° превышает допуск ±{self.max_rotation_deg}°"

        box = cv2.boxPoints(((cx, cy), exp_size, raw_angle)).astype(np.float32)
        src_quad = self._order_quad(box)
        dst_quad = np.array(
            [[0, 0], [self.can_w - 1, 0], [self.can_w - 1, self.can_h - 1], [0, self.can_h - 1]],
            dtype=np.float32,
        )
        M = cv2.getPerspectiveTransform(src_quad, dst_quad)
        warped = cv2.warpPerspective(bgr, M, (self.can_w, self.can_h))

        w_green = float(np.count_nonzero(self.green_mask(warped))) / float(self.can_w * self.can_h)
        if w_green < 0.025:
            return None, "NONE", "Индикатор не обнаружен после выпрямления"

        aligned, screen_type, _ = self._align_and_classify(warped)
        return aligned, screen_type, f"ok_warped (angle={angle:.1f}°)"
