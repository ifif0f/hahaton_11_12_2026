from __future__ import annotations

import threading
from pathlib import Path
from typing import Callable, Dict, List, Optional
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from backend.app.cv.pipeline import PU13Pipeline
from backend.app.engine.cycle_runner import BatchRunner, load_cycle_program
from backend.app.reporting.exporter import (
    compute_analytics,
    export_cycle_archive,
    export_protocol_csv,
    load_all_cycles,
)
from frontend.theme import COLORS, FONT_KPI, show_evidence_dialog


class SupervisorTab(ttk.Frame):

    def __init__(
        self,
        parent: tk.Misc,
        get_pipeline: Callable[[], PU13Pipeline],
        get_operator_id: Callable[[], str],
        storage_root: Path,
    ):
        super().__init__(parent)
        self.get_pipeline = get_pipeline
        self.get_operator_id = get_operator_id
        self.storage_root = Path(storage_root)

        self.cycles: List[Dict] = []
        self.selected_cycle: Optional[Dict] = None
        self._step_evidence_map: Dict[str, tuple[str, str]] = {}
        self.batch_sources: List[str] = []
        self._batch_running = False

        self._build_ui()
        self.refresh_cycles()

    def _build_ui(self) -> None:
        self.sub_nb = ttk.Notebook(self)
        self.sub_nb.pack(fill="both", expand=True, padx=10, pady=10)

        self.tab_protocols = ttk.Frame(self.sub_nb)
        self.tab_batch = ttk.Frame(self.sub_nb)
        self.tab_analytics = ttk.Frame(self.sub_nb)

        self.sub_nb.add(self.tab_protocols, text="📋 Лента циклов и протоколы")
        self.sub_nb.add(self.tab_batch, text="📦 Пакетная обработка (5–20 видео)")
        self.sub_nb.add(self.tab_analytics, text="📊 Аналитика и KPI")

        self._build_protocols_subtab()
        self._build_batch_subtab()
        self._build_analytics_subtab()

    def _build_protocols_subtab(self) -> None:
        top = ttk.Frame(self.tab_protocols, style="Card.TFrame", padding=8)
        top.pack(fill="x", padx=6, pady=(6, 4))
        ttk.Label(top, text="Завершённые циклы испытаний", style="CardTitle.TLabel").pack(side="left")
        ttk.Button(top, text="↻ Обновить", command=self.refresh_cycles).pack(side="left", padx=(12, 4))
        ttk.Button(top, text="Экспорт CSV (UTF-8)", command=self._export_csv).pack(side="right", padx=3)
        ttk.Button(top, text="📥 Скачать ZIP-архив цикла", style="Accent.TButton", command=self._export_zip).pack(side="right", padx=3)

        paned = ttk.Panedwindow(self.tab_protocols, orient="vertical")
        paned.pack(fill="both", expand=True, padx=6, pady=(0, 6))

        # Таблица циклов
        cyc_frame = ttk.Frame(paned, style="Card.TFrame", padding=6)
        cols_c = ("id", "time", "operator", "status", "auto", "frames", "ms", "source")
        self.cycles_tree = ttk.Treeview(cyc_frame, columns=cols_c, show="headings", height=7)
        headers_c = [
            ("id", "ID цикла", 175),
            ("time", "Дата/время", 135),
            ("operator", "Оператор", 100),
            ("status", "Итог", 145),
            ("auto", "Автономно", 80),
            ("frames", "Кадров", 60),
            ("ms", "Ср. мс", 65),
            ("source", "Источник", 180),
        ]
        for cid, title, w in headers_c:
            self.cycles_tree.heading(cid, text=title)
            self.cycles_tree.column(cid, width=w, anchor="center" if cid in ("auto", "frames", "ms") else "w")
        self.cycles_tree.tag_configure("ok", foreground=COLORS["accent"])
        self.cycles_tree.tag_configure("warn", foreground=COLORS["warn"])
        self.cycles_tree.tag_configure("err", foreground=COLORS["error"])
        self.cycles_tree.pack(fill="both", expand=True)
        self.cycles_tree.bind("<<TreeviewSelect>>", self._on_cycle_select)
        paned.add(cyc_frame, weight=1)

        # Протокол выбранного цикла
        proto_frame = ttk.Frame(paned, style="Card.TFrame", padding=6)
        phdr = ttk.Frame(proto_frame, style="Card.TFrame")
        phdr.pack(fill="x", pady=(0, 4))
        self.proto_title_lbl = ttk.Label(phdr, text="Выберите цикл для просмотра протокола (двойной клик — кадр-доказательство)", style="CardTitle.TLabel")
        self.proto_title_lbl.pack(side="left")
        ttk.Button(phdr, text="Открыть кадр-доказательство", command=self._open_proto_evidence).pack(side="right")

        cols_p = ("step", "try", "verdict", "expected", "actual", "conf", "rev", "details")
        self.proto_tree = ttk.Treeview(proto_frame, columns=cols_p, show="headings", height=9)
        headers_p = [
            ("step", "Шаг", 150),
            ("try", "Поп.", 40),
            ("verdict", "Вердикт", 140),
            ("expected", "Ожидалось", 150),
            ("actual", "Факт", 150),
            ("conf", "Увер.", 50),
            ("rev", "Пров.", 48),
            ("details", "Детали", 220),
        ]
        for pid, title, w in headers_p:
            self.proto_tree.heading(pid, text=title)
            self.proto_tree.column(pid, width=w, anchor="center" if pid in ("try", "conf", "rev") else "w")
        self.proto_tree.tag_configure("ok", foreground=COLORS["accent"])
        self.proto_tree.tag_configure("warn", foreground=COLORS["warn"])
        self.proto_tree.tag_configure("err", foreground=COLORS["error"])
        self.proto_tree.pack(fill="both", expand=True)
        self.proto_tree.bind("<Double-1>", lambda _e: self._open_proto_evidence())
        paned.add(proto_frame, weight=2)

    def refresh_cycles(self) -> None:
        self.cycles = load_all_cycles(self.storage_root)
        for item in self.cycles_tree.get_children():
            self.cycles_tree.delete(item)
        for idx, c in enumerate(self.cycles):
            st = c.get("overall_status", "")
            tag = "ok" if st == "соответствует" else ("warn" if st == "расхождение" else "err")
            self.cycles_tree.insert(
                "",
                "end",
                iid=str(idx),
                values=(
                    c.get("cycle_id", ""),
                    c.get("started_at", ""),
                    c.get("operator_id", ""),
                    st,
                    "Да" if c.get("autonomous") else "Нет",
                    c.get("frames_processed", 0),
                    c.get("avg_latency_ms", 0.0),
                    c.get("source_desc", ""),
                ),
                tags=(tag,),
            )
        self._refresh_analytics_ui()

    def _on_cycle_select(self, _event=None) -> None:
        sel = self.cycles_tree.selection()
        if not sel:
            return
        idx = int(sel[0])
        if not (0 <= idx < len(self.cycles)):
            return
        self.selected_cycle = self.cycles[idx]
        self.proto_title_lbl.config(
            text=f"Протокол {self.selected_cycle['cycle_id']} | Оператор: {self.selected_cycle.get('operator_id')} | Версия: {self.selected_cycle.get('algorithm_version')}"
        )

        for item in self.proto_tree.get_children():
            self.proto_tree.delete(item)
        self._step_evidence_map.clear()

        for s in self.selected_cycle.get("steps", []):
            v = s.get("verdict", "")
            tag = "ok" if v == "соответствует" else ("warn" if v == "расхождение" else "err")
            iid = self.proto_tree.insert(
                "",
                "end",
                values=(
                    f"{s.get('step_id')}: {s.get('step_name')}",
                    s.get("attempt", 1),
                    v,
                    s.get("expected_summary", ""),
                    s.get("actual_summary", ""),
                    f"{s.get('avg_confidence', 0.0):.2f}",
                    "Да" if s.get("needs_review") else "Нет",
                    s.get("details", ""),
                ),
                tags=(tag,),
            )
            if s.get("evidence_frame"):
                self._step_evidence_map[iid] = (
                    s["evidence_frame"],
                    f"{s.get('step_id')} (поп. {s.get('attempt')}) — {v} | {s.get('details')}",
                )

    def _open_proto_evidence(self) -> None:
        sel = self.proto_tree.selection()
        if not sel:
            messagebox.showinfo("Выбор строки", "Выберите строку в протоколе для просмотра кадра-доказательства.")
            return
        info = self._step_evidence_map.get(sel[0])
        if not info:
            messagebox.showinfo("Нет кадра", "Для этой строки кадр-доказательство не сохранён.")
            return
        show_evidence_dialog(self, info[0], title="Кадр-доказательство из протокола", details=info[1])

    def _export_csv(self) -> None:
        if not self.selected_cycle:
            messagebox.showwarning("Нет цикла", "Выберите цикл в таблице выше.")
            return
        path = filedialog.asksaveasfilename(
            title="Сохранить протокол CSV (UTF-8)",
            defaultextension=".csv",
            initialfile=f"{self.selected_cycle['cycle_id']}_protocol.csv",
            filetypes=[("CSV UTF-8", "*.csv")],
        )
        if not path:
            return
        export_protocol_csv(self.selected_cycle, path)
        messagebox.showinfo("Экспорт CSV", f"Протокол сохранён:\n{path}")

    def _export_zip(self) -> None:
        if not self.selected_cycle:
            messagebox.showwarning("Нет цикла", "Выберите цикл в таблице выше.")
            return
        path = filedialog.asksaveasfilename(
            title="Сохранить самодостаточный ZIP-архив цикла",
            defaultextension=".zip",
            initialfile=f"{self.selected_cycle['cycle_id']}_archive.zip",
            filetypes=[("ZIP-архив", "*.zip")],
        )
        if not path:
            return
        export_cycle_archive(self.selected_cycle, path)
        messagebox.showinfo("ZIP-архив цикла", f"Самодостаточный архив сохранён:\n{path}")

    def _build_batch_subtab(self) -> None:
        bar = ttk.Frame(self.tab_batch, style="Card.TFrame", padding=10)
        bar.pack(fill="x", padx=6, pady=6)
        ttk.Label(bar, text="Пакетная обработка (изоляция сбоев: ошибка 1 файла не прерывает очередь)", style="CardTitle.TLabel").pack(side="left")
        ttk.Button(bar, text="+ Добавить видео/фото", command=self._batch_add_files).pack(side="right", padx=3)
        ttk.Button(bar, text="+ Добавить папку PNG", command=self._batch_add_folder).pack(side="right", padx=3)
        ttk.Button(bar, text="Очистить", command=self._batch_clear).pack(side="right", padx=3)

        run_bar = ttk.Frame(self.tab_batch, style="Card.TFrame", padding=8)
        run_bar.pack(fill="x", padx=6, pady=(0, 6))
        self.btn_batch_run = ttk.Button(run_bar, text="▶ Запустить пакетную обработку", style="Accent.TButton", command=self._start_batch)
        self.btn_batch_run.pack(side="left", padx=(0, 12))
        self.batch_prog = ttk.Progressbar(run_bar, mode="determinate", length=280)
        self.batch_prog.pack(side="left", padx=6)
        self.batch_status_lbl = ttk.Label(run_bar, text="Очередь пуста", style="Muted.TLabel")
        self.batch_status_lbl.pack(side="left", padx=10)

        cols_b = ("idx", "source", "status", "cycle", "frames", "ms", "err")
        self.batch_tree = ttk.Treeview(self.tab_batch, columns=cols_b, show="headings")
        for cid, title, w in [
            ("idx", "№", 38),
            ("source", "Источник", 280),
            ("status", "Статус", 150),
            ("cycle", "ID цикла", 170),
            ("frames", "Кадров", 60),
            ("ms", "Ср. мс", 65),
            ("err", "Ошибка (если была)", 200),
        ]:
            self.batch_tree.heading(cid, text=title)
            self.batch_tree.column(cid, width=w)
        self.batch_tree.tag_configure("ok", foreground=COLORS["accent"])
        self.batch_tree.tag_configure("err", foreground=COLORS["error"])
        self.batch_tree.pack(fill="both", expand=True, padx=6, pady=(0, 6))

    def _batch_add_files(self) -> None:
        paths = filedialog.askopenfilenames(
            title="Выберите видеофайлы или скриншоты для пакета",
            filetypes=[("Видео и фото", "*.mp4 *.avi *.mkv *.mov *.png *.jpg *.jpeg"), ("Все файлы", "*.*")],
        )
        for p in paths:
            if p not in self.batch_sources:
                self.batch_sources.append(p)
        self._redraw_batch_queue()

    def _batch_add_folder(self) -> None:
        folder = filedialog.askdirectory(title="Выберите папку PNG для добавления в пакет")
        if folder and folder not in self.batch_sources:
            self.batch_sources.append(folder)
            self._redraw_batch_queue()

    def _batch_clear(self) -> None:
        if self._batch_running:
            return
        self.batch_sources.clear()
        self._redraw_batch_queue()

    def _redraw_batch_queue(self) -> None:
        for item in self.batch_tree.get_children():
            self.batch_tree.delete(item)
        for idx, src in enumerate(self.batch_sources, start=1):
            self.batch_tree.insert("", "end", iid=str(idx), values=(idx, src, "в очереди", "", "", "", ""))
        self.batch_status_lbl.config(text=f"Источников в очереди: {len(self.batch_sources)}")

    def _start_batch(self) -> None:
        if self._batch_running or not self.batch_sources:
            return
        self._batch_running = True
        self.btn_batch_run.config(state="disabled")
        self.batch_prog["maximum"] = len(self.batch_sources)
        self.batch_prog["value"] = 0

        def worker():
            program = load_cycle_program()
            runner = BatchRunner(
                pipeline=self.get_pipeline(),
                program=program,
                storage_root=self.storage_root,
                operator_id=self.get_operator_id(),
            )
            results = runner.run_batch(
                list(self.batch_sources),
                max_frames_per_source=30,
                progress_cb=lambda i, tot, src, st: self.after(0, self._on_batch_progress, i, tot, src, st),
            )
            self.after(0, self._on_batch_done, results)

        threading.Thread(target=worker, daemon=True).start()

    def _on_batch_progress(self, idx: int, total: int, src: str, status: str) -> None:
        self.batch_prog["value"] = idx
        self.batch_status_lbl.config(text=f"[{idx}/{total}] {Path(src).name}: {status}")

    def _on_batch_done(self, results: List[Dict]) -> None:
        self._batch_running = False
        self.btn_batch_run.config(state="normal")
        for item in self.batch_tree.get_children():
            self.batch_tree.delete(item)
        ok_cnt = 0
        for idx, r in enumerate(results, start=1):
            tag = "ok" if r["status"] == "OK" else "err"
            if r["status"] == "OK":
                ok_cnt += 1
            self.batch_tree.insert(
                "",
                "end",
                values=(idx, r["source"], r["overall_status"], r["cycle_id"], r["frames"], r["avg_latency_ms"], r["error"]),
                tags=(tag,),
            )
        self.batch_status_lbl.config(text=f"Готово: успешно {ok_cnt} из {len(results)}")
        self.refresh_cycles()


    def _build_analytics_subtab(self) -> None:
        kpi_row = ttk.Frame(self.tab_analytics)
        kpi_row.pack(fill="x", padx=6, pady=6)
        self.kpi_labels: Dict[str, ttk.Label] = {}

        cards = [
            ("total_cycles", "Всего циклов"),
            ("autonomous_pct", "% автономных циклов"),
            ("avg_latency_ms", "Ср. время кадра (мс)"),
            ("avg_course_std_deg", "Повторяемость курса (СКО °)"),
        ]
        for idx, (key, title) in enumerate(cards):
            card = ttk.Frame(kpi_row, style="Card.TFrame", padding=12)
            card.grid(row=0, column=idx, sticky="nsew", padx=4)
            kpi_row.columnconfigure(idx, weight=1)
            ttk.Label(card, text=title, style="Muted.TLabel").pack(anchor="w")
            val_lbl = tk.Label(card, text="0", bg=COLORS["panel"], fg=COLORS["accent"], font=FONT_KPI)
            val_lbl.pack(anchor="w", pady=(4, 0))
            self.kpi_labels[key] = val_lbl

        tables = ttk.Frame(self.tab_analytics)
        tables.pack(fill="both", expand=True, padx=6, pady=(0, 6))
        tables.columnconfigure(0, weight=3)
        tables.columnconfigure(1, weight=2)
        tables.rowconfigure(0, weight=1)

        # Точность и уверенность по полям
        f_card = ttk.Frame(tables, style="Card.TFrame", padding=8)
        f_card.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
        ttk.Label(f_card, text="Точность и уверенность распознавания по полям", style="CardTitle.TLabel").pack(anchor="w", pady=(0, 6))
        self.an_fields_tree = ttk.Treeview(f_card, columns=("field", "conf", "auto_ok", "reads", "rev"), show="headings")
        for cid, title, w in [
            ("field", "Поле", 120),
            ("conf", "Ср. увер.", 85),
            ("auto_ok", "% без проверки", 110),
            ("reads", "Чтений", 75),
            ("rev", "На проверку", 95),
        ]:
            self.an_fields_tree.heading(cid, text=title)
            self.an_fields_tree.column(cid, width=w, anchor="center" if cid != "field" else "w")
        self.an_fields_tree.pack(fill="both", expand=True)

        # Расхождения по шагам и операторам
        d_card = ttk.Frame(tables, style="Card.TFrame", padding=8)
        d_card.grid(row=0, column=1, sticky="nsew")
        ttk.Label(d_card, text="Длительность шагов и расхождения", style="CardTitle.TLabel").pack(anchor="w", pady=(0, 6))
        self.an_disc_tree = ttk.Treeview(d_card, columns=("cat", "name", "val"), show="headings")
        for cid, title, w in [("cat", "Категория", 120), ("name", "Шаг / Оператор", 180), ("val", "Значение", 90)]:
            self.an_disc_tree.heading(cid, text=title)
            self.an_disc_tree.column(cid, width=w)
        self.an_disc_tree.pack(fill="both", expand=True)

    def _refresh_analytics_ui(self) -> None:
        stats = compute_analytics(self.cycles)
        self.kpi_labels["total_cycles"].config(text=str(stats["total_cycles"]))
        self.kpi_labels["autonomous_pct"].config(text=f"{stats['autonomous_pct']:.1f}%")
        self.kpi_labels["avg_latency_ms"].config(text=f"{stats['avg_latency_ms']:.1f}")
        self.kpi_labels["avg_course_std_deg"].config(text=f"{stats['avg_course_std_deg']:.4f}°")

        for item in self.an_fields_tree.get_children():
            self.an_fields_tree.delete(item)
        for fid, m in stats["field_metrics"].items():
            self.an_fields_tree.insert(
                "",
                "end",
                values=(fid, f"{m['avg_confidence']:.3f}", f"{m['auto_ok_pct']:.1f}%", m["total_reads"], m["needs_review"]),
            )

        for item in self.an_disc_tree.get_children():
            self.an_disc_tree.delete(item)
        for sname, dur in stats["step_avg_durations"].items():
            self.an_disc_tree.insert("", "end", values=("Ср. длительность", sname, f"{dur:.2f} с"))
        for sname, cnt in stats["discrepancies_by_step"].items():
            self.an_disc_tree.insert("", "end", values=("Расхождения (шаг)", sname, str(cnt)))
        for op, cnt in stats["discrepancies_by_operator"].items():
            self.an_disc_tree.insert("", "end", values=("Расхождения (опер.)", op, str(cnt)))
