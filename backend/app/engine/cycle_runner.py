"""Движок выполнения циклов испытаний НС по ПУ-13, трекинг ГК и пакетная обработка."""

from __future__ import annotations

import json
import re
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from backend.app.cv.pipeline import PU13Pipeline
from backend.app.engine.anomaly_detector import (
    AnomalyDetector,
    AnomalyEvent,
    parse_dms_to_deg,
    parse_float_safe,
)
from backend.app.ingestion.frame_source import FrameSource, imwrite_unicode
from backend.app.schemas import FrameRecognitionResult

ALGORITHM_VERSION = "pu13-cv-2.0.0"

VERDICT_OK = "соответствует"
VERDICT_MISMATCH = "расхождение"
VERDICT_UNREADABLE = "не удалось прочитать"
VERDICT_TIMEOUT = "ожидание сорвалось по таймауту"
VERDICT_PENDING = "в процессе"


def load_cycle_program(program_path: Optional[str] = None) -> Dict:
    default_path = Path(__file__).resolve().parents[3] / "configs" / "cycle_program.json"
    path = Path(program_path) if program_path else default_path
    if not path.exists():
        raise FileNotFoundError(f"Файл программы цикла не найден: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


@dataclass
class StepAttemptRecord:
    step_id: str
    step_name: str
    attempt: int
    verdict: str
    started_at: str
    finished_at: str
    duration_sec: float
    expected_summary: str
    actual_summary: str
    details: str
    avg_confidence: float
    needs_review: bool
    evidence_frame: Optional[str] = None
    frame_idx: int = 0

    def to_dict(self) -> Dict:
        return asdict(self)


def _evaluate_rule(field_id: str, rule: Dict, actual_val: Optional[str]) -> Tuple[bool, str]:
    """Проверяет одно поле на соответствие правилу из cycle_program.json."""
    if actual_val is None:
        return False, f"{field_id}: не распознано"

    match_type = rule.get("match", "exact")
    if match_type == "exact":
        expected = str(rule["value"])
        ok = actual_val.strip() == expected.strip()
        return ok, f"{field_id}={actual_val} (ожид. {expected})"

    if match_type == "prefix":
        prefix = str(rule["value"])
        ok = actual_val.strip().startswith(prefix)
        return ok, f"{field_id}={actual_val} (ожид. {prefix}*)"

    if match_type == "range":
        val_num = parse_float_safe(actual_val)
        if val_num is None:
            return False, f"{field_id}={actual_val} (ошибка формата числа)"
        lo, hi = float(rule["min"]), float(rule["max"])
        ok = lo <= val_num <= hi
        return ok, f"{field_id}={val_num:.1f} (допуск [{lo}; {hi}])"

    if match_type == "dms_range":
        deg = parse_dms_to_deg(actual_val)
        if deg is None:
            return False, f"{field_id}={actual_val} (ошибка формата DMS)"
        lo, hi = float(rule["min_deg"]), float(rule["max_deg"])
        ok = lo <= deg <= hi
        return ok, f"{field_id}={deg:.2f}° (допуск [{lo}°; {hi}°])"

    if match_type == "regex":
        pattern = str(rule["pattern"])
        ok = re.search(pattern, actual_val) is not None
        return ok, f"{field_id}={actual_val} (шаблон {pattern})"

    return True, f"{field_id}={actual_val}"


class CycleRunner:
    """Конечный автомат выполнения программы испытаний с сохранением кадров-доказательств."""

    def __init__(
        self,
        pipeline: PU13Pipeline,
        program: Dict,
        storage_root: Path,
        operator_id: str = "engineer_01",
        source_desc: str = "",
        panel_config_path: str = "",
        start_step_index: int = 0,
    ):
        self.pipeline = pipeline
        self.program = program
        self.storage_root = Path(storage_root)
        self.operator_id = operator_id
        self.source_desc = source_desc
        self.panel_config_path = panel_config_path

        self.cycle_id = f"CYC_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:4]}"
        self.evidence_dir = self.storage_root / "evidence" / self.cycle_id
        self.cycles_dir = self.storage_root / "cycles"
        self.evidence_dir.mkdir(parents=True, exist_ok=True)
        self.cycles_dir.mkdir(parents=True, exist_ok=True)

        self.steps: List[Dict] = list(program.get("steps", []))
        self.current_step_idx: int = max(0, min(start_step_index, max(0, len(self.steps) - 1)))
        self.step_attempts_count: Dict[str, int] = {}
        self.step_records: List[StepAttemptRecord] = []
        self.anomalies: List[AnomalyEvent] = []
        self.detector = AnomalyDetector()

        self.started_at = datetime.now().isoformat(timespec="seconds")
        self.finished_at: Optional[str] = None
        self._step_start_monotonic = time.monotonic()
        self._step_start_iso = self.started_at

        # Метрики по кадрам для аналитики руководителя
        self.frame_latencies_ms: List[float] = []
        self.field_confidences: Dict[str, List[float]] = {}
        self.field_review_counts: Dict[str, int] = {}
        self.field_total_counts: Dict[str, int] = {}
        self.course_readings_deg: List[float] = []
        self.gk_transitions: List[str] = []
        self.any_needs_review = False
        self.is_finished = False

    def _save_evidence(self, frame_idx: int, tag: str, canonical_bgr: Optional[np.ndarray], result: FrameRecognitionResult) -> Optional[str]:
        if canonical_bgr is None:
            return None
        vis = self.pipeline.draw_overlay(canonical_bgr, result)
        fname = f"frame_{frame_idx:04d}_{tag}.png"
        fpath = self.evidence_dir / fname
        if imwrite_unicode(str(fpath), vis):
            return str(fpath)
        return None

    def rerun_step(self, step_index: int) -> None:
        """Повторный запуск выбранного шага без потери истории предыдущих попыток."""
        if 0 <= step_index < len(self.steps):
            self.current_step_idx = step_index
            self._step_start_monotonic = time.monotonic()
            self._step_start_iso = datetime.now().isoformat(timespec="seconds")
            self.is_finished = False

    def process_result(
        self,
        result: FrameRecognitionResult,
        canonical_bgr: Optional[np.ndarray],
    ) -> Tuple[Optional[StepAttemptRecord], List[AnomalyEvent]]:
        """Обрабатывает результат распознавания 1 кадра в контексте текущего шага цикла."""
        self.frame_latencies_ms.append(result.elapsed_ms)

        # Собираем статистику по полям
        for fid, fr in result.fields.items():
            self.field_confidences.setdefault(fid, []).append(fr.confidence)
            self.field_total_counts[fid] = self.field_total_counts.get(fid, 0) + 1
            if fr.needs_review:
                self.field_review_counts[fid] = self.field_review_counts.get(fid, 0) + 1
                self.any_needs_review = True

        # Показания курса в режиме НАВИГАЦИЯ для расчёта повторяемости азимута/курса
        st_field = result.fields.get("state")
        if st_field and st_field.value:
            if not self.gk_transitions or self.gk_transitions[-1] != st_field.value:
                self.gk_transitions.append(st_field.value)
            if st_field.value == "НАВИГАЦИЯ" and "course" in result.fields:
                deg = parse_dms_to_deg(result.fields["course"].value)
                if deg is not None:
                    self.course_readings_deg.append(deg)

        # Анализ аномалий
        new_anomalies = self.detector.analyze(result)
        if new_anomalies:
            self.anomalies.extend(new_anomalies)
            # Сохраняем кадр-доказательство для критичных аномалий
            if any(a.severity == "error" for a in new_anomalies):
                self._save_evidence(result.frame_idx, "anomaly", canonical_bgr, result)

        if self.is_finished or not self.steps or self.current_step_idx >= len(self.steps):
            return None, new_anomalies

        step = self.steps[self.current_step_idx]
        step_id = step["step_id"]
        step_name = step["name"]
        expectations: Dict[str, Dict] = step.get("expectations", {})
        timeout_sec = float(step.get("timeout_sec", 60))
        elapsed_step = time.monotonic() - self._step_start_monotonic

        # Оценка полей текущего шага
        if not result.panel_detected:
            verdict = VERDICT_UNREADABLE
            details = f"Индикатор не обнаружен: {result.message}"
            actual_summary = "НЕТ ПАНЕЛИ"
            avg_conf = 0.0
            needs_rev = True
        else:
            exp_screen = step.get("expected_screen_type", "ANY")
            checks_ok = True
            detail_parts: List[str] = []
            actual_parts: List[str] = []
            confs: List[float] = []
            needs_rev = False
            unreadable_count = 0

            if exp_screen != "ANY" and result.screen_type != exp_screen:
                checks_ok = False
                detail_parts.append(f"Экран={result.screen_type} (ожид. {exp_screen})")

            for fid, rule in expectations.items():
                fr = result.fields.get(fid)
                val = fr.value if fr else None
                if fr:
                    confs.append(fr.confidence)
                    if fr.needs_review:
                        needs_rev = True
                if val is None:
                    unreadable_count += 1
                ok, msg = _evaluate_rule(fid, rule, val)
                if not ok:
                    checks_ok = False
                detail_parts.append(msg)
                actual_parts.append(f"{fid}={val}")

            avg_conf = sum(confs) / len(confs) if confs else 0.0
            actual_summary = ", ".join(actual_parts) if actual_parts else result.screen_type
            details = "; ".join(detail_parts)

            if checks_ok:
                verdict = VERDICT_OK
            elif elapsed_step > timeout_sec:
                verdict = VERDICT_TIMEOUT
            elif unreadable_count == len(expectations) and expectations:
                verdict = VERDICT_UNREADABLE
            else:
                verdict = VERDICT_MISMATCH

        attempt_num = self.step_attempts_count.get(step_id, 0) + 1
        self.step_attempts_count[step_id] = attempt_num
        ev_path = self._save_evidence(
            result.frame_idx,
            f"{step_id}_try{attempt_num}",
            canonical_bgr,
            result,
        )

        exp_parts = []
        for k, v in expectations.items():
            if "value" in v:
                exp_parts.append(f"{k}:{v['value']}")
            else:
                lo = v.get("min", v.get("min_deg", ""))
                hi = v.get("max", v.get("max_deg", ""))
                exp_parts.append(f"{k}:[{lo};{hi}]")
        expected_summary = ", ".join(exp_parts)
        now_iso = datetime.now().isoformat(timespec="seconds")
        rec = StepAttemptRecord(
            step_id=step_id,
            step_name=step_name,
            attempt=attempt_num,
            verdict=verdict,
            started_at=self._step_start_iso,
            finished_at=now_iso,
            duration_sec=round(elapsed_step, 2),
            expected_summary=expected_summary,
            actual_summary=actual_summary,
            details=details,
            avg_confidence=round(avg_conf, 3),
            needs_review=needs_rev,
            evidence_frame=ev_path,
            frame_idx=result.frame_idx,
        )
        self.step_records.append(rec)

        # Продвигаем шаг вперёд при успехе или таймауте
        if verdict in (VERDICT_OK, VERDICT_TIMEOUT):
            self.current_step_idx += 1
            self._step_start_monotonic = time.monotonic()
            self._step_start_iso = now_iso
            if self.current_step_idx >= len(self.steps):
                self.is_finished = True

        return rec, new_anomalies

    def finalize_and_save(self) -> Dict:
        """Завершает цикл, вычисляет итоговый статус и сохраняет JSON-отчёт в storage/cycles/."""
        self.finished_at = datetime.now().isoformat(timespec="seconds")
        self.is_finished = True

        # Итоговый статус по последним попыткам каждого шага
        latest_by_step: Dict[str, StepAttemptRecord] = {}
        for r in self.step_records:
            latest_by_step[r.step_id] = r

        if not latest_by_step:
            overall = VERDICT_UNREADABLE
        elif all(r.verdict == VERDICT_OK for r in latest_by_step.values()) and len(latest_by_step) == len(self.steps):
            overall = VERDICT_OK
        elif any(r.verdict == VERDICT_TIMEOUT for r in latest_by_step.values()):
            overall = VERDICT_TIMEOUT
        elif any(r.verdict == VERDICT_MISMATCH for r in latest_by_step.values()):
            overall = VERDICT_MISMATCH
        else:
            overall = VERDICT_UNREADABLE

        # Повторяемость курса (СКО в градусах)
        course_std = float(np.std(self.course_readings_deg)) if len(self.course_readings_deg) >= 2 else 0.0
        avg_latency = float(np.mean(self.frame_latencies_ms)) if self.frame_latencies_ms else 0.0

        field_stats = {}
        for fid, vals in self.field_confidences.items():
            total = self.field_total_counts.get(fid, len(vals))
            rev = self.field_review_counts.get(fid, 0)
            field_stats[fid] = {
                "avg_confidence": round(float(np.mean(vals)), 3),
                "total": total,
                "needs_review": rev,
            }

        cycle_data = {
            "cycle_id": self.cycle_id,
            "program_id": self.program.get("program_id", "CUSTOM"),
            "program_name": self.program.get("program_name", "Программа испытаний"),
            "operator_id": self.operator_id,
            "algorithm_version": ALGORITHM_VERSION,
            "source_desc": self.source_desc,
            "panel_config_path": self.panel_config_path,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "overall_status": overall,
            "autonomous": (not self.any_needs_review) and (overall == VERDICT_OK),
            "frames_processed": len(self.frame_latencies_ms),
            "avg_latency_ms": round(avg_latency, 2),
            "course_repeatability_std_deg": round(course_std, 4),
            "gk_transitions": self.gk_transitions,
            "field_stats": field_stats,
            "steps": [r.to_dict() for r in self.step_records],
            "anomalies": [a.to_dict() for a in self.anomalies],
            "program_snapshot": self.program,
            "panel_config_snapshot": self.pipeline.config,
        }

        out_json = self.cycles_dir / f"{self.cycle_id}.json"
        out_json.write_text(json.dumps(cycle_data, ensure_ascii=False, indent=2), encoding="utf-8")
        return cycle_data


class BatchRunner:
    """Пакетная обработка 5–20 видео/папок с изоляцией сбоев."""

    def __init__(self, pipeline: PU13Pipeline, program: Dict, storage_root: Path, operator_id: str = "supervisor_01"):
        self.pipeline = pipeline
        self.program = program
        self.storage_root = Path(storage_root)
        self.operator_id = operator_id

    def run_batch(
        self,
        sources: List[str],
        max_frames_per_source: int = 30,
        progress_cb: Optional[Callable[[int, int, str, str], None]] = None,
    ) -> List[Dict]:
        """Обрабатывает список источников; ошибка одного источника не останавливает остальные."""
        summary: List[Dict] = []
        total = len(sources)
        for idx, src in enumerate(sources, start=1):
            if progress_cb:
                progress_cb(idx, total, src, "в работе")
            try:
                runner = CycleRunner(
                    pipeline=self.pipeline,
                    program=self.program,
                    storage_root=self.storage_root,
                    operator_id=self.operator_id,
                    source_desc=src,
                )
                for pkt in FrameSource.iter_frames(src, max_frames=max_frames_per_source):
                    res, warped = self.pipeline.process_frame(pkt)
                    runner.process_result(res, warped)
                cycle_data = runner.finalize_and_save()
                item = {
                    "source": src,
                    "status": "OK",
                    "cycle_id": cycle_data["cycle_id"],
                    "overall_status": cycle_data["overall_status"],
                    "frames": cycle_data["frames_processed"],
                    "avg_latency_ms": cycle_data["avg_latency_ms"],
                    "error": "",
                }
                summary.append(item)
                if progress_cb:
                    progress_cb(idx, total, src, f"готово ({cycle_data['overall_status']})")
            except Exception as exc:
                item = {
                    "source": src,
                    "status": "ERROR",
                    "cycle_id": "",
                    "overall_status": "ошибка источника",
                    "frames": 0,
                    "avg_latency_ms": 0.0,
                    "error": str(exc),
                }
                summary.append(item)
                if progress_cb:
                    progress_cb(idx, total, src, f"ошибка: {exc}")
        return summary
