"""Детектор аномалий и нестабильностей показаний пульта ПУ-13.001."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional

from backend.app.schemas import FrameRecognitionResult


def parse_dms_to_deg(value: Optional[str]) -> Optional[float]:
    """Преобразует строку вида 000°00'00\" или 58°00'30\"50 в градусы."""
    if not value:
        return None
    m = re.match(r"^\s*(\d{2,3})°(\d{2})'(\d{2})\"(\d{2})?\s*$", value)
    if not m:
        return None
    deg = int(m.group(1))
    mins = int(m.group(2))
    secs = int(m.group(3))
    hundredths = int(m.group(4)) if m.group(4) else 0
    return deg + mins / 60.0 + (secs + hundredths / 100.0) / 3600.0


def parse_float_safe(value: Optional[str]) -> Optional[float]:
    if not value:
        return None
    try:
        return float(value.replace(",", ".").strip())
    except ValueError:
        return None


@dataclass
class AnomalyEvent:
    frame_idx: int
    timestamp_ms: int
    code: str
    severity: str  # "warning" | "error"
    field_id: str
    message: str

    def to_dict(self) -> Dict:
        return asdict(self)


class AnomalyDetector:
    """Отслеживает межкадровые аномалии: пропадание панели, скачки, мерцание, сброс выставки."""

    def __init__(
        self,
        max_height_jump_m: float = 50.0,
        max_course_jump_deg: float = 30.0,
    ):
        self.max_height_jump_m = max_height_jump_m
        self.max_course_jump_deg = max_course_jump_deg
        self._prev_result: Optional[FrameRecognitionResult] = None

    def reset(self) -> None:
        self._prev_result = None

    def analyze(self, result: FrameRecognitionResult) -> List[AnomalyEvent]:
        events: List[AnomalyEvent] = []

        if not result.panel_detected:
            events.append(
                AnomalyEvent(
                    frame_idx=result.frame_idx,
                    timestamp_ms=result.timestamp_ms,
                    code="PANEL_LOST",
                    severity="error",
                    field_id="panel",
                    message=f"Индикатор ПУ-13 не обнаружен ({result.message})",
                )
            )
            return events

        # 1. Поля с низкой уверенностью
        for fid, fr in result.fields.items():
            if fr.needs_review:
                events.append(
                    AnomalyEvent(
                        frame_idx=result.frame_idx,
                        timestamp_ms=result.timestamp_ms,
                        code="LOW_CONFIDENCE",
                        severity="warning",
                        field_id=fid,
                        message=(
                            f"Поле '{fid}': требуется проверка человеком "
                            f"(уверенность {fr.confidence:.2f}, значение={fr.value})"
                        ),
                    )
                )

        # 2. Активные флаги предупреждений ПУ-13 (!, С, Н, И, О)
        warn_field = result.fields.get("warnings")
        if warn_field and warn_field.value and warn_field.value != "NONE":
            events.append(
                AnomalyEvent(
                    frame_idx=result.frame_idx,
                    timestamp_ms=result.timestamp_ms,
                    code="WARNING_ACTIVE",
                    severity="error",
                    field_id="warnings",
                    message=f"Активен сигнал предупреждения на ПУ-13: {warn_field.value}",
                )
            )

        # 3. Межкадровые проверки (только при совпадении типа экрана)
        if (
            self._prev_result is not None
            and self._prev_result.panel_detected
            and self._prev_result.screen_type == result.screen_type
        ):
            prev = self._prev_result

            # Пропадание/мерцание цифр
            for fid, prev_fr in prev.fields.items():
                curr_fr = result.fields.get(fid)
                if prev_fr.value is not None and (curr_fr is None or curr_fr.value is None):
                    events.append(
                        AnomalyEvent(
                            frame_idx=result.frame_idx,
                            timestamp_ms=result.timestamp_ms,
                            code="FLICKER_MISSING",
                            severity="warning",
                            field_id=fid,
                            message=f"Мерцание/пропадание значения поля '{fid}' (было {prev_fr.value})",
                        )
                    )

            # Скачок высоты H
            prev_h = parse_float_safe(prev.fields.get("height_H").value) if "height_H" in prev.fields else None
            curr_h = parse_float_safe(result.fields.get("height_H").value) if "height_H" in result.fields else None
            if prev_h is not None and curr_h is not None:
                diff_h = abs(curr_h - prev_h)
                if diff_h > self.max_height_jump_m:
                    events.append(
                        AnomalyEvent(
                            frame_idx=result.frame_idx,
                            timestamp_ms=result.timestamp_ms,
                            code="VALUE_JUMP",
                            severity="error",
                            field_id="height_H",
                            message=f"Резкий скачок высоты H: {prev_h:.1f} -> {curr_h:.1f} м (Δ={diff_h:.1f} м)",
                        )
                    )

            # Скачок курса (с учётом перехода через 360°)
            prev_c = parse_dms_to_deg(prev.fields.get("course").value) if "course" in prev.fields else None
            curr_c = parse_dms_to_deg(result.fields.get("course").value) if "course" in result.fields else None
            if prev_c is not None and curr_c is not None:
                raw_diff = abs(curr_c - prev_c)
                ang_diff = min(raw_diff, 360.0 - raw_diff)
                if ang_diff > self.max_course_jump_deg:
                    events.append(
                        AnomalyEvent(
                            frame_idx=result.frame_idx,
                            timestamp_ms=result.timestamp_ms,
                            code="VALUE_JUMP",
                            severity="error",
                            field_id="course",
                            message=f"Резкий скачок курса: {prev_c:.2f}° -> {curr_c:.2f}° (Δ={ang_diff:.2f}°)",
                        )
                    )

            # Срыв выставки или навигации обратно в ОЖИДАНИЕ
            prev_st = prev.fields.get("state").value if "state" in prev.fields else None
            curr_st = result.fields.get("state").value if "state" in result.fields else None
            if prev_st and curr_st:
                if (prev_st.startswith("ВЫСТАВКА") or prev_st == "НАВИГАЦИЯ") and curr_st == "ОЖИДАНИЕ":
                    events.append(
                        AnomalyEvent(
                            frame_idx=result.frame_idx,
                            timestamp_ms=result.timestamp_ms,
                            code="STATE_DROP",
                            severity="error",
                            field_id="state",
                            message=f"Нештатный сброс состояния: {prev_st} -> {curr_st}",
                        )
                    )

        self._prev_result = result
        return events
