from __future__ import annotations

import time
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

from backend.app.cv.detector import PanelDetector
from backend.app.cv.preprocess import RasterPreprocessor
from backend.app.cv.recognizer import FieldRecognizer
from backend.app.schemas import FieldResult, FramePacket, FrameRecognitionResult


class PU13Pipeline:
    """Объединяет детекцию, классификацию экрана, предобработку и чтение полей/режимов."""

    STATUS_FIELD_IDS = {"time", "bvk", "state", "mode"}

    def __init__(self, config: Dict):
        self.config = config
        can_w, can_h = config.get("canonical_size", [880, 228])
        self.detector = PanelDetector(
            canonical_size=(can_w, can_h),
            max_rotation_deg=float(config.get("max_rotation_deg", 18.0)),
        )
        self.preprocessor = RasterPreprocessor()
        self.recognizer = FieldRecognizer(config)

    def process_frame(self, packet: FramePacket) -> Tuple[FrameRecognitionResult, Optional[np.ndarray]]:
        t0 = time.perf_counter()
        warped, screen_type, status_msg = self.detector.detect_and_warp(packet.image)
        if warped is None:
            elapsed = (time.perf_counter() - t0) * 1000.0
            return (
                FrameRecognitionResult(
                    frame_idx=packet.frame_idx,
                    timestamp_ms=packet.timestamp_ms,
                    source_name=packet.source_name,
                    panel_detected=False,
                    screen_type="NONE",
                    elapsed_ms=elapsed,
                    fields={},
                    message=status_msg,
                ),
                None,
            )

        enhanced = self.preprocessor.to_green_enhanced(warped)
        fields_out: Dict[str, FieldResult] = {}

        if screen_type == "MAIN_MENU":
            fields_out.update(self.recognizer.recognize_main_menu(warped))
        elif screen_type == "SUBMENU":
            for fcfg in self.config["fields"]:
                if fcfg["id"] in self.STATUS_FIELD_IDS:
                    res = self.recognizer.recognize_field(enhanced, self.preprocessor, fcfg)
                    fields_out[res.field_id] = res
            fields_out.update(self.recognizer.recognize_submenu(warped, enhanced, self.preprocessor))
        else:
            for fcfg in self.config["fields"]:
                res = self.recognizer.recognize_field(enhanced, self.preprocessor, fcfg)
                fields_out[res.field_id] = res

        elapsed = (time.perf_counter() - t0) * 1000.0
        return (
            FrameRecognitionResult(
                frame_idx=packet.frame_idx,
                timestamp_ms=packet.timestamp_ms,
                source_name=packet.source_name,
                panel_detected=True,
                screen_type=screen_type,
                elapsed_ms=elapsed,
                fields=fields_out,
                message=status_msg,
            ),
            warped,
        )

    def draw_overlay(self, canonical_bgr: np.ndarray, result: FrameRecognitionResult) -> np.ndarray:
        vis = canonical_bgr.copy()
        for fcfg in self.config["fields"]:
            if fcfg["id"] not in result.fields:
                continue
            x1, y1, x2, y2 = fcfg["roi"]
            fr = result.fields[fcfg["id"]]
            color = (0, 220, 0) if not fr.needs_review else (0, 140, 255)
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 1)
            tag = f"{fcfg['id']}:{fr.confidence:.2f}"
            cv2.putText(vis, tag, (x1 + 2, max(12, y1 + 11)), cv2.FONT_HERSHEY_SIMPLEX, 0.36, color, 1)
        return vis