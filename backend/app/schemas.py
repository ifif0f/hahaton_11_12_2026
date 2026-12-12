"""Общие структуры данных для конвейера распознавания ПУ-13.001."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, Optional

import numpy as np


@dataclass
class FramePacket:
    frame_idx: int
    timestamp_ms: int
    image: np.ndarray
    source_name: str


@dataclass
class FieldResult:
    field_id: str
    value: Optional[str]
    raw: str
    confidence: float
    needs_review: bool


@dataclass
class FrameRecognitionResult:
    frame_idx: int
    timestamp_ms: int
    source_name: str
    panel_detected: bool
    screen_type: str
    elapsed_ms: float
    fields: Dict[str, FieldResult]
    message: str = ""

    def to_dict(self) -> Dict:
        return {
            "frame_idx": self.frame_idx,
            "timestamp_ms": self.timestamp_ms,
            "source_name": self.source_name,
            "panel_detected": self.panel_detected,
            "screen_type": self.screen_type,
            "elapsed_ms": round(self.elapsed_ms, 2),
            "message": self.message,
            "fields": {k: asdict(v) for k, v in self.fields.items()},
        }
