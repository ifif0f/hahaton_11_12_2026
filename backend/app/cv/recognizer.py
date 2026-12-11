"""Распознавание числовых полей, состояний, режимов, меню и активного пункта ПУ-13."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from backend.app.cv.detector import PanelDetector
from backend.app.cv.preprocess import RasterPreprocessor
from backend.app.cv.templates import (
    BVK_TEMPLATE,
    LARGE_DIGIT_TEMPLATES,
    MENU_TITLE_TEMPLATES,
    MODE_TEMPLATES,
    SMALL_DIGIT_TEMPLATES,
    STATE_TEMPLATES,
)
from backend.app.schemas import FieldResult


class FieldRecognizer:
    """Распознаёт числовые поля, состояния, режимы, меню и активный пункт курсора ПУ-13."""

    def __init__(self, config: Dict):
        self.conf_thr = float(config.get("confidence_threshold", 0.72))
        self.menus = config.get("menus", {})

    @staticmethod
    def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
        na = float(np.linalg.norm(a))
        nb = float(np.linalg.norm(b))
        if na < 1e-6 or nb < 1e-6:
            return 0.0
        cos_fg = float(np.sum(a * b)) / (na * nb)
        a_bg, b_bg = 1.0 - a, 1.0 - b
        cos_bg = float(np.sum(a_bg * b_bg)) / (
            float(np.linalg.norm(a_bg)) * float(np.linalg.norm(b_bg)) + 1e-6
        )
        return 0.65 * cos_fg + 0.35 * cos_bg

    @staticmethod
    def _tight_norm(bw: np.ndarray, out_w: int, out_h: int) -> Optional[np.ndarray]:
        ys = np.where((bw > 0).sum(axis=1) > 0)[0]
        xs = np.where((bw > 0).sum(axis=0) > 0)[0]
        if len(ys) == 0 or len(xs) == 0:
            return None
        crop = bw[ys[0] : ys[-1] + 1, xs[0] : xs[-1] + 1]
        resized = cv2.resize(crop, (out_w, out_h), interpolation=cv2.INTER_AREA)
        return (resized > 90).astype(np.float32)

    @staticmethod
    def _find_char_spans(bw: np.ndarray, min_col_px: int = 2, min_w: int = 5) -> List[Tuple[int, int]]:
        col_sum = (bw > 0).sum(axis=0)
        active = col_sum >= min_col_px
        spans: List[Tuple[int, int]] = []
        in_span = False
        start = 0
        for x, flag in enumerate(active):
            if flag and not in_span:
                start = x
                in_span = True
            elif not flag and in_span:
                if x - start >= min_w:
                    spans.append((start, x))
                in_span = False
        if in_span and len(active) - start >= min_w:
            spans.append((start, len(active)))
        return spans

    def _match_digit(self, glyph_bw: np.ndarray, small: bool = False) -> Tuple[str, float]:
        norm = self._tight_norm(glyph_bw, 8, 12)
        if norm is None:
            return "_", 0.0
        if float(norm.mean()) < 0.08:
            return "?", 0.2
        bank = SMALL_DIGIT_TEMPLATES if small else LARGE_DIGIT_TEMPLATES
        best_ch, best_score = "?", 0.0
        for ch, tpl in bank.items():
            score = self._cosine_sim(norm, tpl)
            if score > best_score:
                best_ch, best_score = ch, score
        if best_score < 0.56:
            return "?", best_score
        return best_ch, best_score

    def _read_time_digits(self, bw_roi: np.ndarray) -> Tuple[str, float]:
        spans = self._find_char_spans(bw_roi, min_col_px=2, min_w=6)
        valid = []
        for x1, x2 in spans:
            ys = np.where((bw_roi[:, x1:x2] > 0).sum(axis=1) > 0)[0]
            if len(ys) > 0 and (ys[-1] - ys[0] + 1) >= 14:
                if (x2 - x1) > 24:
                    mid = (x1 + x2) // 2
                    valid.extend([(x1, mid), (mid, x2)])
                else:
                    valid.append((x1, x2))

        if len(valid) == 5:
            valid = [valid[0], valid[1], valid[3], valid[4]]
        elif len(valid) > 4:
            valid = [s for s in valid if (s[1] - s[0]) >= 9]

        digits, scores = [], []
        for x1, x2 in valid:
            ch, sc = self._match_digit(bw_roi[:, x1:x2], small=True)
            digits.append(ch)
            scores.append(sc)
        if not digits:
            return "", 0.0
        return "".join(digits), float(np.mean(scores))

    def _read_large_digits(
        self,
        bw_roi: np.ndarray,
        min_char_w: int = 13,
        min_char_h: int = 30,
        max_char_w: int = 28,
    ) -> Tuple[str, float]:
        spans = self._find_char_spans(bw_roi, min_col_px=2, min_w=min_char_w)
        digits: List[str] = []
        scores: List[float] = []

        for x1, x2 in spans:
            w = x2 - x1
            sub = bw_roi[:, x1:x2]
            ys = np.where((sub > 0).sum(axis=1) > 0)[0]
            if len(ys) == 0:
                continue
            ch_h = int(ys[-1] - ys[0] + 1)
            if ch_h < min_char_h:
                continue
            if w > max_char_w:
                mid = (x1 + x2) // 2
                for sx1, sx2 in [(x1, mid), (mid, x2)]:
                    ch, sc = self._match_digit(bw_roi[:, sx1:sx2], small=False)
                    digits.append(ch)
                    scores.append(sc)
            else:
                ch, sc = self._match_digit(sub, small=False)
                digits.append(ch)
                scores.append(sc)

        if not digits:
            return "", 0.0
        return "".join(digits), float(np.mean(scores))

    def _format_numeric(self, raw_digits: str, field_type: str, expected_digits: int) -> Tuple[Optional[str], float]:
        if len(raw_digits) != expected_digits or "?" in raw_digits or "_" in raw_digits:
            return None, 0.55

        if field_type == "time":
            hh, mm = int(raw_digits[:2]), int(raw_digits[2:])
            if 0 <= hh <= 24 and 0 <= mm <= 59:
                return f"{raw_digits[:2]}:{raw_digits[2:]}", 1.0
            return None, 0.5
        if field_type == "dms_lat":
            return f"{raw_digits[0:2]}°{raw_digits[2:4]}'{raw_digits[4:6]}\"{raw_digits[6:8]}", 1.0
        if field_type == "dms_lon":
            return f"{raw_digits[0:3]}°{raw_digits[3:5]}'{raw_digits[5:7]}\"{raw_digits[7:9]}", 1.0
        if field_type == "dms_course":
            return f"{raw_digits[0:3]}°{raw_digits[3:5]}'{raw_digits[5:7]}\"", 1.0
        if field_type == "height":
            return f"{raw_digits[0:4]}.{raw_digits[4]}", 1.0
        return raw_digits, 1.0

    def _read_state(self, bw_roi: np.ndarray) -> Tuple[Optional[str], str, float]:
        spans = self._find_char_spans(bw_roi, min_col_px=2, min_w=5)
        if not spans:
            return None, "", 0.0

        split_idx = None
        for i in range(len(spans) - 1):
            if spans[i + 1][0] - spans[i][1] >= 16:
                split_idx = i
                break

        candidates: List[Tuple[str, float, str]] = []
        if split_idx is not None:
            left_x1, left_x2 = spans[0][0], spans[split_idx][1]
            left_norm = self._tight_norm(bw_roi[:, left_x1:left_x2], 36, 10)
            if left_norm is not None:
                sc_v = self._cosine_sim(left_norm, STATE_TEMPLATES["ВЫСТАВКА"])
                right_spans = spans[split_idx + 1 :]
                expanded: List[Tuple[int, int]] = []
                for rx1, rx2 in right_spans:
                    if rx2 - rx1 > 24:
                        mid = (rx1 + rx2) // 2
                        expanded.extend([(rx1, mid), (mid, rx2)])
                    else:
                        expanded.append((rx1, rx2))
                min_digits = ""
                min_scores = []
                for rx1, rx2 in expanded[:2]:
                    d, dsc = self._match_digit(bw_roi[:, rx1:rx2], small=True)
                    min_digits += d
                    min_scores.append(dsc)
                valid_min = len(min_digits) == 2 and "?" not in min_digits and min_digits[0] == "0"
                label = f"ВЫСТАВКА {min_digits}м" if valid_min else "ВЫСТАВКА"
                total_sc = 0.78 * sc_v + 0.22 * (float(np.mean(min_scores)) if min_scores else 0.7)
                candidates.append((label, total_sc, label))

        full_norm = self._tight_norm(bw_roi[:, spans[0][0] : spans[-1][1]], 36, 10)
        if full_norm is not None:
            for name in ("ОЖИДАНИЕ", "НАВИГАЦИЯ"):
                sc = self._cosine_sim(full_norm, STATE_TEMPLATES[name])
                candidates.append((name, sc, name))

        if not candidates:
            return None, "", 0.0
        best_val, best_sc, best_raw = max(candidates, key=lambda item: item[1])
        return best_val, best_raw, best_sc

    def _read_mode(self, bw_roi: np.ndarray) -> Tuple[Optional[str], str, float]:
        spans = self._find_char_spans(bw_roi, min_col_px=2, min_w=5)
        if not spans:
            return None, "", 0.0
        x1, x2 = spans[0][0], spans[-1][1]
        width = x2 - x1
        norm = self._tight_norm(bw_roi[:, x1:x2], 32, 10)
        if norm is None:
            return None, "", 0.0

        best_name, best_sc = None, 0.0
        for name, tpl in MODE_TEMPLATES.items():
            sc = self._cosine_sim(norm, tpl)
            if name == "БИН+СНС" and width < 95:
                sc *= 0.65
            elif name in ("БИН", "СНС") and width > 95:
                sc *= 0.65
            if sc > best_sc:
                best_name, best_sc = name, sc
        return best_name, best_name or "", best_sc

    def _read_bvk(self, bw_roi: np.ndarray) -> Tuple[str, str, float]:
        if float(np.count_nonzero(bw_roi)) / float(bw_roi.size + 1) < 0.05:
            return "OFF", "", 0.99
        norm = self._tight_norm(bw_roi, 18, 10)
        if norm is None:
            return "OFF", "", 0.99
        sc = self._cosine_sim(norm, BVK_TEMPLATE)
        if sc >= 0.68:
            return "БВК", "БВК", sc
        return "OFF", "", max(0.85, 1.0 - sc)

    def _read_warning(self, bw_roi: np.ndarray) -> Tuple[str, str, float]:
        spans = self._find_char_spans(bw_roi, min_col_px=3, min_w=4)
        if not spans:
            return "NONE", "", 0.99
        return "WARNING_ACTIVE", "!", 0.90

    def recognize_submenu(
        self,
        canonical_bgr: np.ndarray,
        enhanced_gray: np.ndarray,
        preprocessor: RasterPreprocessor,
    ) -> Dict[str, FieldResult]:
        bw_left = preprocessor.binarize_roi(enhanced_gray[10:44, 8:295])
        bw_wide = preprocessor.binarize_roi(enhanced_gray[10:44, 8:395])
        norm_left = self._tight_norm(bw_left, 40, 10)
        norm_wide = self._tight_norm(bw_wide, 40, 10)

        best_key, best_sc = "Гирокомпасир-е", 0.0
        for key, tpl in MENU_TITLE_TEMPLATES.items():
            cand_norm = norm_wide if key == "Выбор типа коорд-т" else norm_left
            if cand_norm is None:
                continue
            sc = self._cosine_sim(cand_norm, tpl)
            if sc > best_sc:
                best_key, best_sc = key, sc

        display_title = best_key
        gk_duration = None
        if best_key == "Гирокомпасир-е":
            bw_dur = preprocessor.binarize_roi(enhanced_gray[10:44, 295:345])
            spans = self._find_char_spans(bw_dur, min_col_px=2, min_w=6)
            if spans:
                sub = bw_dur[:, spans[0][0] : min(spans[0][1], spans[0][0] + 18)]
                norm_d = self._tight_norm(sub, 8, 12)
                if norm_d is not None:
                    best_d, best_dsc = max(
                        ((d, self._cosine_sim(norm_d, SMALL_DIGIT_TEMPLATES[d])) for d in ("8", "5", "3")),
                        key=lambda x: x[1],
                    )
                    if best_dsc >= 0.60:
                        gk_duration = f"{best_d} мин"
                        display_title = f"Гирокомпасир-е {best_d}мин"

        gmask = PanelDetector.green_mask(canonical_bgr)
        items = self.menus.get(best_key, [])
        row_bands = [(58, 112), (112, 166), (166, 220)]
        densities = [float((gmask[y1:y2, 20:760] > 0).mean()) for (y1, y2) in row_bands[: len(items)]]
        if densities:
            sel_idx = int(np.argmax(densities))
            max_d = densities[sel_idx]
            second_d = max([d for i, d in enumerate(densities) if i != sel_idx], default=0.0)
            sel_conf = min(0.99, round(0.55 + (max_d - second_d) * 1.1, 3))
            selected_label = items[sel_idx]
        else:
            sel_conf = 0.0
            selected_label = None

        out: Dict[str, FieldResult] = {
            "menu_title": FieldResult(
                field_id="menu_title",
                value=display_title,
                raw=best_key,
                confidence=round(float(best_sc), 3),
                needs_review=best_sc < 0.65,
            ),
            "selected_item": FieldResult(
                field_id="selected_item",
                value=selected_label,
                raw=selected_label or "",
                confidence=sel_conf,
                needs_review=sel_conf < self.conf_thr or selected_label is None,
            ),
        }
        if gk_duration:
            out["gk_duration"] = FieldResult(
                field_id="gk_duration",
                value=gk_duration,
                raw=gk_duration,
                confidence=0.92,
                needs_review=False,
            )
        return out

    def recognize_main_menu(self, canonical_bgr: np.ndarray) -> Dict[str, FieldResult]:
        gmask = PanelDetector.green_mask(canonical_bgr)
        grid = self.menus.get("MAIN_MENU", [])
        h, w = gmask.shape[:2]
        row_h, col_w = h // 4, w // 2

        all_d: List[Tuple[float, str]] = []
        for r_idx, row in enumerate(grid[:4]):
            for c_idx, label in enumerate(row[:2]):
                patch = gmask[r_idx * row_h : (r_idx + 1) * row_h, c_idx * col_w : (c_idx + 1) * col_w]
                all_d.append((float((patch > 0).mean()), label))

        if all_d:
            all_d.sort(key=lambda x: x[0], reverse=True)
            best_d, best_label = all_d[0]
            second_d = all_d[1][0] if len(all_d) > 1 else 0.0
            conf = min(0.99, round(0.55 + (best_d - second_d) * 1.4, 3))
        else:
            best_label, conf = None, 0.0

        return {
            "menu_title": FieldResult("menu_title", "Главное меню", "MAIN_MENU", 0.95, False),
            "selected_item": FieldResult(
                "selected_item", best_label, best_label or "", conf, conf < self.conf_thr or best_label is None
            ),
        }

    def recognize_field(self, enhanced_gray: np.ndarray, preprocessor: RasterPreprocessor, cfg: Dict) -> FieldResult:
        x1, y1, x2, y2 = cfg["roi"]
        roi_gray = enhanced_gray[y1:y2, x1:x2]
        bw_roi = preprocessor.binarize_roi(roi_gray)
        fid, ftype = cfg["id"], cfg["type"]

        if ftype == "state":
            val, raw, conf = self._read_state(bw_roi)
        elif ftype == "mode":
            val, raw, conf = self._read_mode(bw_roi)
        elif ftype == "bvk_flag":
            val, raw, conf = self._read_bvk(bw_roi)
        elif ftype == "warning_flag":
            val, raw, conf = self._read_warning(bw_roi)
        elif ftype == "time":
            raw, sc = self._read_time_digits(bw_roi)
            val, penalty = self._format_numeric(raw, ftype, cfg.get("expected_digits", 4))
            conf = sc * penalty
        else:
            raw, sc = self._read_large_digits(bw_roi, min_char_w=13, min_char_h=30, max_char_w=28)
            val, penalty = self._format_numeric(raw, ftype, cfg.get("expected_digits", len(raw)))
            conf = sc * penalty

        needs_review = conf < self.conf_thr or (val is None)
        return FieldResult(
            field_id=fid,
            value=None if needs_review and val is None else val,
            raw=raw,
            confidence=round(float(conf), 3),
            needs_review=needs_review,
        )
