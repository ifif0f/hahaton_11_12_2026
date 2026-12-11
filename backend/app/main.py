

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

from backend.app.config_loader import load_panel_config
from backend.app.cv.pipeline import PU13Pipeline
from backend.app.ingestion.frame_source import FrameSource, imwrite_unicode


def _ask_sources_interactive() -> List[str]:
    """Открывает диалог выбора одного или нескольких скриншотов/видео ."""
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        selected = filedialog.askopenfilenames(
            title="Выберите один или несколько скриншотов / видео пульта ПУ-13 (Ctrl/Shift)",
            filetypes=[
                ("Изображения и видео", "*.png *.jpg *.jpeg *.bmp *.mp4 *.avi *.mov"),
                ("Все файлы", "*.*"),
            ],
        )
        root.destroy()
        if selected:
            return list(selected)
    except Exception:
        pass

    raw = input("Введите путь к файлу/папке или несколько путей через ';' (или 0 для камеры): ").strip()
    return [item.strip().strip('"').strip("'") for item in raw.split(";") if item.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Распознавание панели пульта ПУ-13.001")
    parser.add_argument("source_pos", nargs="*", help="Один или несколько путей к скриншотам/папке/видео")
    parser.add_argument("--source", "-s", nargs="+", default=None, help="Пути к скриншотам, папке, видео или 0")
    parser.add_argument("--config", default=None, help="Путь к JSON-конфигурации (по умолчанию configs/pu13_panel.json)")
    parser.add_argument("--out-json", default=None, help="Сохранить результаты распознавания в JSON")
    parser.add_argument("--save-overlay", default=None, help="Файл (1 кадр) или папка (последовательность) для ROI")
    parser.add_argument("--max-frames", type=int, default=0, help="Ограничение числа кадров (0 = все)")
    args = parser.parse_args()

    sources = args.source or args.source_pos
    if not sources:
        sources = _ask_sources_interactive()
        if not sources:
            print("Файлы не выбраны. Пример: python -m backend.app.main frame1.png frame2.png")
            return

    config = load_panel_config(args.config)
    pipeline = PU13Pipeline(config)

    results: List[Dict] = []
    overlay_target = Path(args.save_overlay) if args.save_overlay else None
    for pkt in FrameSource.iter_sources(sources, max_frames=args.max_frames):
        res, warped = pipeline.process_frame(pkt)
        results.append(res.to_dict())

        if overlay_target is not None and warped is not None:
            vis = pipeline.draw_overlay(warped, res)
            if len(sources) == 1 and overlay_target.suffix:
                if pkt.frame_idx == 0:
                    imwrite_unicode(str(overlay_target), vis)
            else:
                overlay_target.mkdir(parents=True, exist_ok=True)
                out_img = overlay_target / f"{pkt.frame_idx:04d}_{Path(pkt.source_name).stem}_overlay.png"
                imwrite_unicode(str(out_img), vis)

    if len(results) == 1:
        output: object = results[0]
    else:
        avg_ms = round(sum(r["elapsed_ms"] for r in results) / len(results), 2) if results else 0.0
        output = {
            "total_frames": len(results),
            "detected_frames": sum(1 for r in results if r["panel_detected"]),
            "avg_elapsed_ms": avg_ms,
            "frames": results,
        }

    text = json.dumps(output, ensure_ascii=False, indent=2)
    if args.out_json:
        Path(args.out_json).write_text(text, encoding="utf-8")
        print(f"Сохранено в {args.out_json} (кадров: {len(results)})")
    else:
        print(text)


if __name__ == "__main__":
    main()
