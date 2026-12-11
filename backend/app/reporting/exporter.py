"""Экспорт протоколов (CSV UTF-8), самодостаточных ZIP-архивов и аналитика циклов."""

from __future__ import annotations

import csv
import json
import zipfile
from pathlib import Path
from typing import Dict, List

import numpy as np


def export_protocol_csv(cycle_data: Dict, output_csv_path: str | Path) -> Path:
    """Экспортирует протокол цикла в CSV UTF-8-SIG (корректно открывается в Excel на Windows)."""
    out_path = Path(output_csv_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    headers = [
        "ID цикла",
        "Оператор",
        "Версия алгоритма",
        "Шаг",
        "Название шага",
        "Попытка",
        "Вердикт",
        "Начало",
        "Окончание",
        "Длительность (с)",
        "Ожидалось",
        "Фактические значения",
        "Средняя уверенность",
        "Требуется проверка",
        "Детали",
        "Кадр-доказательство",
    ]

    with out_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f, delimiter=";")
        writer.writerow(headers)
        for step in cycle_data.get("steps", []):
            ev_name = Path(step["evidence_frame"]).name if step.get("evidence_frame") else ""
            writer.writerow(
                [
                    cycle_data.get("cycle_id", ""),
                    cycle_data.get("operator_id", ""),
                    cycle_data.get("algorithm_version", ""),
                    step.get("step_id", ""),
                    step.get("step_name", ""),
                    step.get("attempt", 1),
                    step.get("verdict", ""),
                    step.get("started_at", ""),
                    step.get("finished_at", ""),
                    step.get("duration_sec", 0.0),
                    step.get("expected_summary", ""),
                    step.get("actual_summary", ""),
                    step.get("avg_confidence", 0.0),
                    "Да" if step.get("needs_review") else "Нет",
                    step.get("details", ""),
                    ev_name,
                ]
            )
    return out_path


def export_cycle_archive(cycle_data: Dict, output_zip_path: str | Path) -> Path:
    """Формирует самодостаточный ZIP-архив цикла: протокол, конфиги, кадры-доказательства, метаданные."""
    out_zip = Path(output_zip_path)
    out_zip.parent.mkdir(parents=True, exist_ok=True)

    tmp_csv = out_zip.with_suffix(".tmp.csv")
    export_protocol_csv(cycle_data, tmp_csv)

    try:
        with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.write(tmp_csv, arcname="protocol.csv")
            zf.writestr(
                "cycle_report.json",
                json.dumps(cycle_data, ensure_ascii=False, indent=2),
            )
            if "program_snapshot" in cycle_data:
                zf.writestr(
                    "configs/cycle_program.json",
                    json.dumps(cycle_data["program_snapshot"], ensure_ascii=False, indent=2),
                )
            if "panel_config_snapshot" in cycle_data:
                zf.writestr(
                    "configs/pu13_panel.json",
                    json.dumps(cycle_data["panel_config_snapshot"], ensure_ascii=False, indent=2),
                )

            added_frames = set()
            for step in cycle_data.get("steps", []):
                ev = step.get("evidence_frame")
                if ev and ev not in added_frames:
                    ev_path = Path(ev)
                    if ev_path.exists():
                        zf.write(ev_path, arcname=f"evidence/{ev_path.name}")
                        added_frames.add(ev)
    finally:
        if tmp_csv.exists():
            tmp_csv.unlink()

    return out_zip


def load_all_cycles(storage_root: str | Path) -> List[Dict]:
    """Загружает все сохранённые циклы испытаний из storage/cycles/ (новые сверху)."""
    cycles_dir = Path(storage_root) / "cycles"
    if not cycles_dir.exists():
        return []
    cycles: List[Dict] = []
    for fpath in sorted(cycles_dir.glob("*.json"), reverse=True):
        try:
            cycles.append(json.loads(fpath.read_text(encoding="utf-8")))
        except Exception:
            continue
    return cycles


def compute_analytics(cycles: List[Dict]) -> Dict:
    """Агрегирует KPI и аналитику по всем завершённым циклам для роли руководителя."""
    if not cycles:
        return {
            "total_cycles": 0,
            "autonomous_pct": 0.0,
            "avg_latency_ms": 0.0,
            "avg_course_std_deg": 0.0,
            "field_metrics": {},
            "step_avg_durations": {},
            "discrepancies_by_operator": {},
            "discrepancies_by_step": {},
        }

    total = len(cycles)
    autonomous_cnt = sum(1 for c in cycles if c.get("autonomous"))
    latencies = [float(c.get("avg_latency_ms", 0.0)) for c in cycles if c.get("frames_processed", 0) > 0]
    course_stds = [float(c.get("course_repeatability_std_deg", 0.0)) for c in cycles]

    field_confs: Dict[str, List[float]] = {}
    field_totals: Dict[str, int] = {}
    field_reviews: Dict[str, int] = {}
    step_durations: Dict[str, List[float]] = {}
    disc_by_op: Dict[str, int] = {}
    disc_by_step: Dict[str, int] = {}

    for c in cycles:
        op = c.get("operator_id", "unknown")
        for fid, st in c.get("field_stats", {}).items():
            field_confs.setdefault(fid, []).append(float(st.get("avg_confidence", 0.0)))
            field_totals[fid] = field_totals.get(fid, 0) + int(st.get("total", 0))
            field_reviews[fid] = field_reviews.get(fid, 0) + int(st.get("needs_review", 0))

        for s in c.get("steps", []):
            sname = s.get("step_name", s.get("step_id", "Шаг"))
            step_durations.setdefault(sname, []).append(float(s.get("duration_sec", 0.0)))
            if s.get("verdict") != "соответствует":
                disc_by_op[op] = disc_by_op.get(op, 0) + 1
                disc_by_step[sname] = disc_by_step.get(sname, 0) + 1

    field_metrics = {}
    for fid, confs in field_confs.items():
        tot = max(1, field_totals.get(fid, 1))
        rev = field_reviews.get(fid, 0)
        field_metrics[fid] = {
            "avg_confidence": round(float(np.mean(confs)), 3),
            "auto_ok_pct": round(100.0 * (tot - rev) / tot, 1),
            "total_reads": tot,
            "needs_review": rev,
        }

    return {
        "total_cycles": total,
        "autonomous_pct": round(100.0 * autonomous_cnt / total, 1),
        "avg_latency_ms": round(float(np.mean(latencies)), 2) if latencies else 0.0,
        "avg_course_std_deg": round(float(np.mean(course_stds)), 4) if course_stds else 0.0,
        "field_metrics": field_metrics,
        "step_avg_durations": {k: round(float(np.mean(v)), 2) for k, v in step_durations.items()},
        "discrepancies_by_operator": disc_by_op,
        "discrepancies_by_step": disc_by_step,
    }
