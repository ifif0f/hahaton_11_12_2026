from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Callable, Dict, Iterator, List, Optional
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np

from backend.app.cv.pipeline import PU13Pipeline
from backend.app.engine.cycle_runner import CycleRunner, load_cycle_program
from backend.app.ingestion.frame_source import FrameSource
from backend.app.schemas import FramePacket
from frontend.theme import COLORS, FONT_MONO, bgr_to_photoimage, show_evidence_dialog


class LiveCycleTab(ttk.Frame):
    def __init__(
        self,
        parent: tk.Misc,
        get_pipeline: Callable[[], PU13Pipeline],
        get_operator_id: Callable[[], str],
        storage_root: Path,
        on_cycle_saved: Optional[Callable[[], None]] = None,
    ):
        super().__init__(parent)
        self.get_pipeline = get_pipeline
        self.get_operator_id = get_operator_id
        self.storage_root = Path(storage_root)
        self.on_cycle_saved = on_cycle_saved

        self.program_path: Path = Path(__file__).resolve().parents[2] / "configs" / "cycle_program.json"
        self.program: Dict = load_cycle_program(str(self.program_path))

        self.selected_sources: List[str] = []
        self.source_mode = tk.StringVar(value="files") 
        self.camera_var = tk.StringVar(value="0")
        self.show_roi_var = tk.BooleanVar(value=True)
        self.delay_ms_var = tk.IntVar(value=500)
        self.start_step_var = tk.StringVar(value="")

        self.runner: Optional[CycleRunner] = None
        self._running = False
        self._paused = False
        self._worker_thread: Optional[threading.Thread] = None
        self._frame_iter: Optional[Iterator[FramePacket]] = None
        self._last_raw_bgr: Optional[np.ndarray] = None
        self._last_photo = None
        self._step_evidence_map: Dict[str, tuple[str, str]] = {}

        self._build_ui()
        self._refresh_step_dropdown()

    def _build_ui(self) -> None:
        ctrl = ttk.Frame(self, style="Card.TFrame", padding=10)
        ctrl.pack(fill="x", padx=10, pady=(10, 6))

        row1 = ttk.Frame(ctrl, style="Card.TFrame")
        row1.pack(fill="x")
        ttk.Label(row1, text="Источник кадров:", style="CardTitle.TLabel").pack(side="left", padx=(0, 8))
        ttk.Button(row1, text="Скриншоты (1 или несколько)", command=self._pick_images).pack(side="left", padx=3)
        ttk.Button(row1, text="Папка PNG", command=self._pick_folder).pack(side="left", padx=3)
        ttk.Button(row1, text="Видеофайл", command=self._pick_video).pack(side="left", padx=3)

        ttk.Label(row1, text="Камера / RTSP:", style="Card.TLabel").pack(side="left", padx=(12, 4))
        ttk.Entry(row1, textvariable=self.camera_var, width=18).pack(side="left", padx=2)
        ttk.Button(row1, text="Выбрать камеру", command=self._pick_camera).pack(side="left", padx=3)

        self.source_lbl = ttk.Label(row1, text="Источник не выбран", style="Muted.TLabel")
        self.source_lbl.pack(side="right", padx=6)

        row2 = ttk.Frame(ctrl, style="Card.TFrame")
        row2.pack(fill="x", pady=(8, 0))
        ttk.Label(row2, text="Программа:", style="CardTitle.TLabel").pack(side="left", padx=(0, 6))
        self.prog_lbl = ttk.Label(row2, text=self.program.get("program_name", ""), style="Card.TLabel")
        self.prog_lbl.pack(side="left", padx=(0, 8))
        ttk.Button(row2, text="Загрузить JSON...", command=self._pick_program).pack(side="left", padx=3)

        ttk.Label(row2, text="Начать с шага:", style="Card.TLabel").pack(side="left", padx=(12, 4))
        self.start_step_cb = ttk.Combobox(row2, textvariable=self.start_step_var, state="readonly", width=30)
        self.start_step_cb.pack(side="left", padx=3)

        ttk.Checkbutton(row2, text="ROI-разметка", variable=self.show_roi_var).pack(side="left", padx=(12, 4))

        row3 = ttk.Frame(ctrl, style="Card.TFrame")
        row3.pack(fill="x", pady=(8, 0))
        self.btn_start = ttk.Button(row3, text="▶ Старт цикла", style="Accent.TButton", command=self.start_cycle)
        self.btn_start.pack(side="left", padx=3)
        self.btn_pause = ttk.Button(row3, text="⏸ Пауза", command=self.toggle_pause, state="disabled")
        self.btn_pause.pack(side="left", padx=3)
        self.btn_rerun = ttk.Button(row3, text="↻ Повторить шаг", command=self.rerun_selected_step, state="disabled")
        self.btn_rerun.pack(side="left", padx=3)
        self.btn_stop = ttk.Button(row3, text="■ Завершить и сохранить", style="Danger.TButton", command=self.stop_and_save, state="disabled")
        self.btn_stop.pack(side="left", padx=3)

        ttk.Label(row3, text="Интервал кадров (мс):", style="Card.TLabel").pack(side="left", padx=(14, 4))
        ttk.Spinbox(row3, from_=50, to=5000, increment=50, textvariable=self.delay_ms_var, width=6).pack(side="left")

        self.status_badge = ttk.Label(row3, text="ГОТОВ К ЗАПУСКУ", style="CardTitle.TLabel")
        self.status_badge.pack(side="right", padx=8)

        body = ttk.Frame(self)
        body.pack(fill="both", expand=True, padx=10, pady=(0, 10))
        body.columnconfigure(0, weight=3)
        body.columnconfigure(1, weight=2)
        body.rowconfigure(0, weight=1)

        left = ttk.Frame(body)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
        left.rowconfigure(0, weight=1)
        left.rowconfigure(1, weight=1)
        left.columnconfigure(0, weight=1)

        cam_card = ttk.Frame(left, style="Card.TFrame", padding=8)
        cam_card.grid(row=0, column=0, sticky="nsew", pady=(0, 6))
        cam_hdr = ttk.Frame(cam_card, style="Card.TFrame")
        cam_hdr.pack(fill="x")
        ttk.Label(cam_hdr, text="Экран ПУ-13 (канонический 880×228)", style="CardTitle.TLabel").pack(side="left")
        self.meta_lbl = ttk.Label(cam_hdr, text="Экран: — | Задержка: — мс", style="Muted.TLabel")
        self.meta_lbl.pack(side="right")

        self.video_lbl = tk.Label(
            cam_card,
            text="Выберите скриншоты, видео или камеру и нажмите «Старт цикла»",
            bg="#020617",
            fg=COLORS["muted"],
            height=11,
        )
        self.video_lbl.pack(fill="both", expand=True, pady=(6, 0))

        steps_card = ttk.Frame(left, style="Card.TFrame", padding=8)
        steps_card.grid(row=1, column=0, sticky="nsew")
        shdr = ttk.Frame(steps_card, style="Card.TFrame")
        shdr.pack(fill="x", pady=(0, 4))
        ttk.Label(shdr, text="Ход программы испытаний (двойной клик — кадр-доказательство)", style="CardTitle.TLabel").pack(side="left")
        ttk.Button(shdr, text="Открыть кадр", command=self._open_selected_step_evidence).pack(side="right")

        cols_steps = ("step", "try", "verdict", "actual", "conf")
        self.steps_tree = ttk.Treeview(steps_card, columns=cols_steps, show="headings", height=7)
        self.steps_tree.heading("step", text="Шаг")
        self.steps_tree.heading("try", text="Поп.")
        self.steps_tree.heading("verdict", text="Вердикт")
        self.steps_tree.heading("actual", text="Факт. значения")
        self.steps_tree.heading("conf", text="Увер.")
        self.steps_tree.column("step", width=180)
        self.steps_tree.column("try", width=42, anchor="center")
        self.steps_tree.column("verdict", width=155)
        self.steps_tree.column("actual", width=220)
        self.steps_tree.column("conf", width=55, anchor="center")
        self.steps_tree.tag_configure("ok", foreground=COLORS["accent"])
        self.steps_tree.tag_configure("warn", foreground=COLORS["warn"])
        self.steps_tree.tag_configure("err", foreground=COLORS["error"])
        self.steps_tree.pack(fill="both", expand=True)
        self.steps_tree.bind("<Double-1>", lambda _e: self._open_selected_step_evidence())

        right = ttk.Frame(body)
        right.grid(row=0, column=1, sticky="nsew")
        right.rowconfigure(0, weight=3)
        right.rowconfigure(1, weight=2)
        right.columnconfigure(0, weight=1)

        fields_card = ttk.Frame(right, style="Card.TFrame", padding=8)
        fields_card.grid(row=0, column=0, sticky="nsew", pady=(0, 6))
        ttk.Label(fields_card, text="Распознанные показания ПУ-13", style="CardTitle.TLabel").pack(anchor="w", pady=(0, 4))

        cols_f = ("field", "value", "conf", "status")
        self.fields_tree = ttk.Treeview(fields_card, columns=cols_f, show="headings", height=11)
        self.fields_tree.heading("field", text="Поле")
        self.fields_tree.heading("value", text="Значение")
        self.fields_tree.heading("conf", text="Увер.")
        self.fields_tree.heading("status", text="Статус")
        self.fields_tree.column("field", width=110)
        self.fields_tree.column("value", width=155)
        self.fields_tree.column("conf", width=55, anchor="center")
        self.fields_tree.column("status", width=130)
        self.fields_tree.tag_configure("ok", foreground=COLORS["accent"])
        self.fields_tree.tag_configure("review", foreground=COLORS["warn"])
        self.fields_tree.tag_configure("none", foreground=COLORS["error"])
        self.fields_tree.pack(fill="both", expand=True)

        log_card = ttk.Frame(right, style="Card.TFrame", padding=8)
        log_card.grid(row=1, column=0, sticky="nsew")
        ttk.Label(log_card, text="Лента событий и аномалий", style="CardTitle.TLabel").pack(anchor="w", pady=(0, 4))
        self.log_text = tk.Text(
            log_card,
            bg="#020617",
            fg=COLORS["fg"],
            font=FONT_MONO,
            height=8,
            state="disabled",
            wrap="word",
            bd=0,
        )
        self.log_text.tag_configure("ok", foreground=COLORS["accent"])
        self.log_text.tag_configure("warn", foreground=COLORS["warn"])
        self.log_text.tag_configure("err", foreground=COLORS["error"])
        self.log_text.pack(fill="both", expand=True)

    def _refresh_step_dropdown(self) -> None:
        steps = self.program.get("steps", [])
        labels = [f"{i + 1}. {s['step_id']} — {s['name']}" for i, s in enumerate(steps)]
        self.start_step_cb["values"] = labels
        if labels:
            self.start_step_cb.current(0)

    def _pick_images(self) -> None:
        paths = filedialog.askopenfilenames(
            title="Выберите 1 или несколько скриншотов ПУ-13",
            filetypes=[("Изображения", "*.png *.jpg *.jpeg *.bmp *.webp"), ("Все файлы", "*.*")],
        )
        if paths:
            self.selected_sources = list(paths)
            self.source_mode.set("files")
            self.source_lbl.config(text=f"Скриншоты: {len(paths)} шт.")

    def _pick_folder(self) -> None:
        folder = filedialog.askdirectory(title="Выберите папку с последовательностью PNG/JPG")
        if folder:
            self.selected_sources = [folder]
            self.source_mode.set("folder")
            self.source_lbl.config(text=f"Папка: {Path(folder).name}")

    def _pick_video(self) -> None:
        path = filedialog.askopenfilename(
            title="Выберите видеофайл испытаний",
            filetypes=[("Видео", "*.mp4 *.avi *.mkv *.mov"), ("Все файлы", "*.*")],
        )
        if path:
            self.selected_sources = [path]
            self.source_mode.set("video")
            self.source_lbl.config(text=f"Видео: {Path(path).name}")

    def _pick_camera(self) -> None:
        cam = self.camera_var.get().strip() or "0"
        self.selected_sources = [cam]
        self.source_mode.set("camera")
        self.source_lbl.config(text=f"Поток: {cam}")

    def _pick_program(self) -> None:
        path = filedialog.askopenfilename(
            title="Выберите JSON-программу цикла испытаний",
            filetypes=[("JSON", "*.json")],
        )
        if path:
            try:
                self.program = json.loads(Path(path).read_text(encoding="utf-8"))
                self.program_path = Path(path)
                self.prog_lbl.config(text=self.program.get("program_name", Path(path).name))
                self._refresh_step_dropdown()
            except Exception as exc:
                messagebox.showerror("Ошибка JSON", f"Не удалось загрузить программу:\n{exc}")

    def get_last_raw_frame(self) -> Optional[np.ndarray]:
        return self._last_raw_bgr

    def _append_log(self, msg: str, tag: str = "") -> None:
        self.log_text.configure(state="normal")
        ts = time.strftime("%H:%M:%S")
        self.log_text.insert("end", f"[{ts}] {msg}\n", tag)
        self.log_text.see("end")
        self.log_text.configure(state="disabled")

    def start_cycle(self) -> None:
        if not self.selected_sources:
            messagebox.showwarning("Нет источника", "Сначала выберите скриншоты, папку PNG, видео или камеру.")
            return
        if self._running:
            return

        start_idx = max(0, self.start_step_cb.current())
        pipeline = self.get_pipeline()
        source_desc = ", ".join(Path(s).name for s in self.selected_sources[:3])
        if len(self.selected_sources) > 3:
            source_desc += f" (+{len(self.selected_sources) - 3})"

        self.runner = CycleRunner(
            pipeline=pipeline,
            program=self.program,
            storage_root=self.storage_root,
            operator_id=self.get_operator_id(),
            source_desc=source_desc,
            start_step_index=start_idx,
        )

        for item in self.steps_tree.get_children():
            self.steps_tree.delete(item)
        self._step_evidence_map.clear()
        self.log_text.configure(state="normal")
        self.log_text.delete("1.0", "end")
        self.log_text.configure(state="disabled")

        self._append_log(f"Запущен цикл {self.runner.cycle_id} с шага #{start_idx + 1}", "ok")
        self._running = True
        self._paused = False
        self.btn_start.config(state="disabled")
        self.btn_pause.config(state="normal", text="⏸ Пауза")
        self.btn_rerun.config(state="normal")
        self.btn_stop.config(state="normal")
        self.status_badge.config(text="ИДЁТ ИСПЫТАНИЕ", foreground=COLORS["accent"])

        self._worker_thread = threading.Thread(target=self._run_loop, daemon=True)
        self._worker_thread.start()

    def toggle_pause(self) -> None:
        if not self._running:
            return
        self._paused = not self._paused
        self.btn_pause.config(text="▶ Продолжить" if self._paused else "⏸ Пауза")
        self.status_badge.config(
            text="ПАУЗА" if self._paused else "ИДЁТ ИСПЫТАНИЕ",
            foreground=COLORS["warn"] if self._paused else COLORS["accent"],
        )

    def rerun_selected_step(self) -> None:
        if not self.runner:
            return
        idx = max(0, self.start_step_cb.current())
        self.runner.rerun_step(idx)
        self._append_log(f"Повторный запуск шага #{idx + 1} (история попыток сохранена)", "warn")

    def stop_and_save(self) -> None:
        self._running = False
        self._paused = False
        if self.runner:
            cycle_data = self.runner.finalize_and_save()
            self._append_log(
                f"Цикл сохранён: {cycle_data['cycle_id']} | Итог: {cycle_data['overall_status']}",
                "ok" if cycle_data["overall_status"] == "соответствует" else "warn",
            )
            self.runner = None
            if self.on_cycle_saved:
                self.on_cycle_saved()
        self._reset_buttons()

    def _reset_buttons(self) -> None:
        self.btn_start.config(state="normal")
        self.btn_pause.config(state="disabled", text="⏸ Пауза")
        self.btn_rerun.config(state="disabled")
        self.btn_stop.config(state="disabled")
        self.status_badge.config(text="ЗАВЕРШЕНО", foreground=COLORS["info"])

    def _run_loop(self) -> None:
        try:
            if self.source_mode.get() == "files" and len(self.selected_sources) > 1:
                gen = FrameSource.iter_sources(self.selected_sources, max_frames=None)
            else:
                gen = FrameSource.iter_frames(self.selected_sources[0], max_frames=None)

            for pkt in gen:
                while self._paused and self._running:
                    time.sleep(0.1)
                if not self._running or not self.runner:
                    break

                pipeline = self.get_pipeline()
                res, warped = pipeline.process_frame(pkt)
                step_rec, anomalies = self.runner.process_result(res, warped)

                vis_bgr = warped
                if vis_bgr is not None and self.show_roi_var.get():
                    vis_bgr = pipeline.draw_overlay(vis_bgr, res)
                elif vis_bgr is None:
                    vis_bgr = pkt.image

                self._last_raw_bgr = pkt.image
                self.after(0, self._update_frame_ui, res, vis_bgr, step_rec, anomalies)

                delay_s = max(0.03, self.delay_ms_var.get() / 1000.0)
                time.sleep(delay_s)

            if self._running and self.runner:
                self.after(0, self.stop_and_save)
        except Exception as exc:
            self.after(0, self._handle_worker_error, str(exc))

    def _handle_worker_error(self, err_msg: str) -> None:
        self._append_log(f"Ошибка источника кадров: {err_msg}", "err")
        self._running = False
        self._reset_buttons()

    def _update_frame_ui(self, res, vis_bgr, step_rec, anomalies) -> None:
        photo = bgr_to_photoimage(vis_bgr, max_w=640, max_h=220)
        self._last_photo = photo
        self.video_lbl.config(image=photo, text="")

        sla_ok = "OK" if res.elapsed_ms <= 300.0 else ">300мс!"
        det_txt = res.screen_type if res.panel_detected else "НЕТ ПАНЕЛИ"
        self.meta_lbl.config(
            text=f"Кадр #{res.frame_idx} ({res.source_name}) | Экран: {det_txt} | {res.elapsed_ms:.1f} мс ({sla_ok})"
        )

        for item in self.fields_tree.get_children():
            self.fields_tree.delete(item)
        if not res.panel_detected:
            self.fields_tree.insert("", "end", values=("panel", "—", "0.00", "Индикатор не обнаружен"), tags=("none",))
        else:
            for fid, fr in res.fields.items():
                if fr.value is None:
                    status_txt, tag = "Не прочитано", "none"
                elif fr.needs_review:
                    status_txt, tag = "Требуется проверка", "review"
                else:
                    status_txt, tag = "OK", "ok"
                self.fields_tree.insert(
                    "",
                    "end",
                    values=(fid, fr.value if fr.value is not None else "—", f"{fr.confidence:.2f}", status_txt),
                    tags=(tag,),
                )

        if step_rec is not None:
            tag = "ok" if step_rec.verdict == "соответствует" else ("warn" if step_rec.verdict == "расхождение" else "err")
            iid = self.steps_tree.insert(
                "",
                "end",
                values=(
                    f"{step_rec.step_id}: {step_rec.step_name}",
                    step_rec.attempt,
                    step_rec.verdict,
                    step_rec.actual_summary,
                    f"{step_rec.avg_confidence:.2f}",
                ),
                tags=(tag,),
            )
            self.steps_tree.see(iid)
            if step_rec.evidence_frame:
                self._step_evidence_map[iid] = (
                    step_rec.evidence_frame,
                    f"{step_rec.step_id} (попытка {step_rec.attempt}) — {step_rec.verdict} | {step_rec.details}",
                )

        for a in anomalies:
            tag = "err" if a.severity == "error" else "warn"
            self._append_log(f"[{a.code}] {a.message}", tag)

    def _open_selected_step_evidence(self) -> None:
        sel = self.steps_tree.selection()
        if not sel:
            messagebox.showinfo("Выбор шага", "Выберите строку шага в таблице, чтобы открыть кадр-доказательство.")
            return
        info = self._step_evidence_map.get(sel[0])
        if not info:
            messagebox.showinfo("Нет кадра", "Для этой строки кадр-доказательство не сохранён.")
            return
        show_evidence_dialog(self, info[0], title="Кадр-доказательство шага", details=info[1])
