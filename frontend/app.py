from __future__ import annotations

import json
import threading
import time
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
from PIL import Image, ImageTk

from backend.app.config_loader import DEFAULT_CONFIG_PATH, load_panel_config
from backend.app.cv.pipeline import PU13Pipeline
from backend.app.engine.cycle_runner import CycleRunner, load_cycle_program
from backend.app.ingestion.frame_source import FrameSource
from backend.app.reporting.exporter import export_cycle_archive, export_protocol_csv


def bgr_to_tk(bgr, max_w=720, max_h=240):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    scale = min(max_w / max(1, w), max_h / max(1, h), 1.4)
    img = Image.fromarray(rgb).resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.LANCZOS)
    return ImageTk.PhotoImage(img)


class SimplePU13App:

    def __init__(self):
        self.root = tk.Tk()
        self.root.title("ПУ-13 — Контроль испытаний НС (ПАО ПНППК)")
        self.root.geometry("1120x680")
        self.root.configure(bg="#111827")

        self.repo_root = Path(__file__).resolve().parents[1]
        self.storage_root = self.repo_root / "storage"
        self.config_path = DEFAULT_CONFIG_PATH
        self.config = load_panel_config(str(self.config_path))
        self.pipeline = PU13Pipeline(self.config)
        self.program = load_cycle_program()

        self.sources: list[str] = []
        self.running = False
        self.runner: CycleRunner | None = None
        self.last_cycle: dict | None = None
        self._photo = None

        self.role_var = tk.StringVar(value="Инженер-испытатель")
        self.show_roi_var = tk.BooleanVar(value=True)

        self._setup_style()
        self._build_ui()

    def _setup_style(self):
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure(".", background="#111827", foreground="#f3f4f6", font=("Segoe UI", 10))
        style.configure("TFrame", background="#111827")
        style.configure("TLabel", background="#111827", foreground="#f3f4f6")
        style.configure("TButton", background="#1f2937", foreground="#f3f4f6", padding=(10, 5))
        style.map("TButton", background=[("active", "#374151")])
        style.configure("Green.TButton", background="#15803d", foreground="#ffffff", font=("Segoe UI", 10, "bold"), padding=(12, 5))
        style.map("Green.TButton", background=[("active", "#22c55e")])
        style.configure("Treeview", background="#1f2937", foreground="#f3f4f6", fieldbackground="#1f2937", rowheight=24)
        style.configure("Treeview.Heading", background="#374151", foreground="#ffffff", font=("Segoe UI", 10, "bold"))

    def _build_ui(self):
        top = ttk.Frame(self.root, padding=10)
        top.pack(fill="x")

        ttk.Button(top, text="📷 Фото (1 или несколько)", command=self._pick_files).pack(side="left", padx=3)
        ttk.Button(top, text="📁 Папка PNG", command=self._pick_folder).pack(side="left", padx=3)
        ttk.Button(top, text="🎬 Видео", command=self._pick_video).pack(side="left", padx=3)

        self.btn_start = ttk.Button(top, text="▶ Старт", style="Green.TButton", command=self.start)
        self.btn_start.pack(side="left", padx=(14, 3))
        self.btn_stop = ttk.Button(top, text="■ Стоп", command=self.stop, state="disabled")
        self.btn_stop.pack(side="left", padx=3)

        ttk.Checkbutton(top, text="ROI", variable=self.show_roi_var).pack(side="left", padx=10)

        # Роль и экспорт справа
        ttk.Button(top, text="ZIP", command=self._export_zip).pack(side="right", padx=3)
        ttk.Button(top, text="CSV", command=self._export_csv).pack(side="right", padx=3)
        ttk.Button(top, text="ROI JSON", command=self._open_roi_window).pack(side="right", padx=3)

        role_cb = ttk.Combobox(
            top,
            textvariable=self.role_var,
            values=["Инженер-испытатель", "Руководитель испытаний"],
            state="readonly",
            width=22,
        )
        role_cb.pack(side="right", padx=(0, 8))

        self.info_lbl = ttk.Label(self.root, text="Выберите скриншоты, папку PNG или видео и нажмите «Старт»", foreground="#9ca3af")
        self.info_lbl.pack(fill="x", padx=12, pady=(0, 6))

        main = ttk.Frame(self.root, padding=(10, 0, 10, 10))
        main.pack(fill="both", expand=True)
        main.columnconfigure(0, weight=3)
        main.columnconfigure(1, weight=2)
        main.rowconfigure(0, weight=1)

        left = ttk.Frame(main)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        left.rowconfigure(0, weight=1)
        left.rowconfigure(1, weight=1)
        left.columnconfigure(0, weight=1)

        self.video_lbl = tk.Label(left, text="Экран ПУ-13", bg="#030712", fg="#6b7280", height=11)
        self.video_lbl.grid(row=0, column=0, sticky="nsew", pady=(0, 8))

        self.log_box = tk.Text(left, bg="#030712", fg="#e5e7eb", font=("Consolas", 10), state="disabled", bd=0)
        self.log_box.grid(row=1, column=0, sticky="nsew")

        cols = ("field", "value", "conf", "status")
        self.tree = ttk.Treeview(main, columns=cols, show="headings")
        self.tree.heading("field", text="Поле")
        self.tree.heading("value", text="Значение")
        self.tree.heading("conf", text="Увер.")
        self.tree.heading("status", text="Статус")
        self.tree.column("field", width=105)
        self.tree.column("value", width=155)
        self.tree.column("conf", width=55, anchor="center")
        self.tree.column("status", width=115)
        self.tree.tag_configure("ok", foreground="#22c55e")
        self.tree.tag_configure("warn", foreground="#f59e0b")
        self.tree.tag_configure("err", foreground="#ef4444")
        self.tree.grid(row=0, column=1, sticky="nsew")

    def _pick_files(self):
        paths = filedialog.askopenfilenames(
            title="Выберите скриншоты ПУ-13",
            filetypes=[("Изображения", "*.png *.jpg *.jpeg *.bmp"), ("Все файлы", "*.*")],
        )
        if paths:
            self.sources = list(paths)
            self.info_lbl.config(text=f"Выбрано скриншотов: {len(paths)}")

    def _pick_folder(self):
        folder = filedialog.askdirectory(title="Выберите папку со скриншотами PNG")
        if folder:
            self.sources = [folder]
            self.info_lbl.config(text=f"Папка: {folder}")

    def _pick_video(self):
        path = filedialog.askopenfilename(
            title="Выберите видеофайл",
            filetypes=[("Видео", "*.mp4 *.avi *.mkv *.mov"), ("Все файлы", "*.*")],
        )
        if path:
            self.sources = [path]
            self.info_lbl.config(text=f"Видео: {Path(path).name}")

    def _log(self, text: str):
        self.log_box.configure(state="normal")
        self.log_box.insert("end", f"[{time.strftime('%H:%M:%S')}] {text}\n")
        self.log_box.see("end")
        self.log_box.configure(state="disabled")

    def start(self):
        if not self.sources:
            messagebox.showwarning("Нет источника", "Сначала выберите фото, папку PNG или видео.")
            return
        if self.running:
            return

        self.running = True
        self.btn_start.config(state="disabled")
        self.btn_stop.config(state="normal")
        self.log_box.configure(state="normal")
        self.log_box.delete("1.0", "end")
        self.log_box.configure(state="disabled")

        self.runner = CycleRunner(
            pipeline=self.pipeline,
            program=self.program,
            storage_root=self.storage_root,
            operator_id=self.role_var.get(),
            source_desc=", ".join(Path(s).name for s in self.sources[:3]),
        )
        self._log(f"Старт цикла {self.runner.cycle_id} ({self.role_var.get()})")
        threading.Thread(target=self._worker, daemon=True).start()

    def stop(self):
        self.running = False
        if self.runner:
            self.last_cycle = self.runner.finalize_and_save()
            self._log(f"Цикл сохранён: {self.last_cycle['cycle_id']} | Итог: {self.last_cycle['overall_status']}")
            self.runner = None
        self.btn_start.config(state="normal")
        self.btn_stop.config(state="disabled")

    def _worker(self):
        try:
            gen = FrameSource.iter_sources(self.sources) if len(self.sources) > 1 else FrameSource.iter_frames(self.sources[0])
            for pkt in gen:
                if not self.running or not self.runner:
                    break
                res, warped = self.pipeline.process_frame(pkt)
                step_rec, anomalies = self.runner.process_result(res, warped)

                vis = warped if warped is not None else pkt.image
                if warped is not None and self.show_roi_var.get():
                    vis = self.pipeline.draw_overlay(warped, res)

                self.root.after(0, self._render_frame, res, vis, step_rec, anomalies)
                time.sleep(0.4)

            if self.running:
                self.root.after(0, self.stop)
        except Exception as exc:
            self.root.after(0, lambda: (self._log(f"Ошибка: {exc}"), self.stop()))

    def _render_frame(self, res, vis, step_rec, anomalies):
        self._photo = bgr_to_tk(vis)
        self.video_lbl.config(image=self._photo, text="")

        screen = res.screen_type if res.panel_detected else "ИНДИКАТОР НЕ ОБНАРУЖЕН"
        self.info_lbl.config(text=f"Кадр #{res.frame_idx} ({res.source_name}) | Экран: {screen} | {res.elapsed_ms:.1f} мс")

        for item in self.tree.get_children():
            self.tree.delete(item)
        if not res.panel_detected:
            self.tree.insert("", "end", values=("panel", "—", "0.00", "Не обнаружен"), tags=("err",))
        else:
            for fid, fr in res.fields.items():
                if fr.value is None:
                    st, tag = "Не прочитано", "err"
                elif fr.needs_review:
                    st, tag = "Проверка", "warn"
                else:
                    st, tag = "OK", "ok"
                self.tree.insert("", "end", values=(fid, fr.value or "—", f"{fr.confidence:.2f}", st), tags=(tag,))

        if step_rec:
            self._log(f"{step_rec.step_id}: {step_rec.verdict} ({step_rec.actual_summary})")
        for a in anomalies:
            self._log(f"[{a.code}] {a.message}")

    def _export_csv(self):
        if not self.last_cycle:
            messagebox.showinfo("Нет данных", "Сначала проведите хотя бы один цикл испытаний.")
            return
        path = filedialog.asksaveasfilename(defaultextension=".csv", initialfile=f"{self.last_cycle['cycle_id']}.csv", filetypes=[("CSV", "*.csv")])
        if path:
            export_protocol_csv(self.last_cycle, path)
            messagebox.showinfo("Готово", f"Протокол CSV сохранён:\n{path}")

    def _export_zip(self):
        if not self.last_cycle:
            messagebox.showinfo("Нет данных", "Сначала проведите хотя бы один цикл испытаний.")
            return
        path = filedialog.asksaveasfilename(defaultextension=".zip", initialfile=f"{self.last_cycle['cycle_id']}.zip", filetypes=[("ZIP", "*.zip")])
        if path:
            export_cycle_archive(self.last_cycle, path)
            messagebox.showinfo("Готово", f"ZIP-архив цикла сохранён:\n{path}")

    def _open_roi_window(self):
        win = tk.Toplevel(self.root)
        win.title("Конфигурация ROI (configs/pu13_panel.json)")
        win.geometry("680x500")
        win.configure(bg="#111827")

        txt = tk.Text(win, bg="#030712", fg="#e5e7eb", font=("Consolas", 10))
        txt.pack(fill="both", expand=True, padx=10, pady=10)
        txt.insert("1.0", json.dumps(self.config, ensure_ascii=False, indent=2))

        def save():
            try:
                new_cfg = json.loads(txt.get("1.0", "end"))
                self.config_path.write_text(json.dumps(new_cfg, ensure_ascii=False, indent=2), encoding="utf-8")
                self.config = new_cfg
                self.pipeline = PU13Pipeline(new_cfg)
                messagebox.showinfo("Сохранено", "Конфигурация ROI применена.", parent=win)
                win.destroy()
            except Exception as exc:
                messagebox.showerror("Ошибка JSON", str(exc), parent=win)

        ttk.Button(win, text="Сохранить и применить", style="Green.TButton", command=save).pack(pady=(0, 10))

    def run(self):
        self.root.mainloop()


def main():
    SimplePU13App().run()


if __name__ == "__main__":
    main()