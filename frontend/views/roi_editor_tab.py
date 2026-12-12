from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Callable, Dict, Optional
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

from backend.app.cv.pipeline import PU13Pipeline
from backend.app.ingestion.frame_source import imread_unicode
from frontend.theme import COLORS


class RoiEditorTab(ttk.Frame):

    CANVAS_W = 880
    CANVAS_H = 228
    HANDLE_SIZE = 7

    def __init__(
        self,
        parent: tk.Misc,
        config_path: Path,
        get_pipeline: Callable[[], PU13Pipeline],
        on_config_applied: Callable[[Dict, Path], None],
        get_live_frame: Optional[Callable[[], Optional[np.ndarray]]] = None,
    ):
        super().__init__(parent)
        self.config_path = Path(config_path)
        self.get_pipeline = get_pipeline
        self.on_config_applied = on_config_applied
        self.get_live_frame = get_live_frame

        self.config_data: Dict = copy.deepcopy(get_pipeline().config)
        self.selected_idx: Optional[int] = None
        self._bg_photo: Optional[ImageTk.PhotoImage] = None
        self._drag_mode: Optional[str] = None  # "move" | "resize"
        self._drag_start = (0, 0)
        self._orig_roi = [0, 0, 0, 0]

        self.id_var = tk.StringVar()
        self.label_var = tk.StringVar()
        self.type_var = tk.StringVar()
        self.conf_var = tk.StringVar()
        self.x1_var = tk.IntVar()
        self.y1_var = tk.IntVar()
        self.x2_var = tk.IntVar()
        self.y2_var = tk.IntVar()

        self._build_ui()
        self._populate_list()
        self._redraw_canvas()

    def _build_ui(self) -> None:
        bar = ttk.Frame(self, style="Card.TFrame", padding=10)
        bar.pack(fill="x", padx=10, pady=(10, 6))

        ttk.Label(bar, text="Редактор конфигурации пульта (без правки кода):", style="CardTitle.TLabel").pack(side="left", padx=(0, 10))
        ttk.Button(bar, text="Загрузить фон-скриншот", command=self._load_bg_image).pack(side="left", padx=3)
        ttk.Button(bar, text="Взять кадр из Live", command=self._grab_live_frame).pack(side="left", padx=3)
        ttk.Button(bar, text="Импорт JSON", command=self._import_json).pack(side="left", padx=3)
        ttk.Button(bar, text="Экспорт JSON", command=self._export_json).pack(side="left", padx=3)
        ttk.Button(bar, text="Сохранить и применить", style="Accent.TButton", command=self._save_and_apply).pack(side="right", padx=3)

        canvas_card = ttk.Frame(self, style="Card.TFrame", padding=10)
        canvas_card.pack(fill="x", padx=10, pady=(0, 6))
        ttk.Label(
            canvas_card,
            text="Перетаскивайте рамку ROI мышью для перемещения; тяните за жёлтый квадрат в правом нижнем углу для изменения размера.",
            style="Muted.TLabel",
        ).pack(anchor="w", pady=(0, 6))

        self.canvas = tk.Canvas(
            canvas_card,
            width=self.CANVAS_W,
            height=self.CANVAS_H,
            bg="#020617",
            highlightthickness=1,
            highlightbackground=COLORS["border"],
            cursor="crosshair",
        )
        self.canvas.pack()
        self.canvas.bind("<ButtonPress-1>", self._on_mouse_down)
        self.canvas.bind("<B1-Motion>", self._on_mouse_move)
        self.canvas.bind("<ButtonRelease-1>", self._on_mouse_up)

        bottom = ttk.Frame(self)
        bottom.pack(fill="both", expand=True, padx=10, pady=(0, 10))
        bottom.columnconfigure(0, weight=1)
        bottom.columnconfigure(1, weight=1)
        bottom.rowconfigure(0, weight=1)

        list_card = ttk.Frame(bottom, style="Card.TFrame", padding=8)
        list_card.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
        lhdr = ttk.Frame(list_card, style="Card.TFrame")
        lhdr.pack(fill="x", pady=(0, 6))
        ttk.Label(lhdr, text="Список полей конфигурации", style="CardTitle.TLabel").pack(side="left")
        ttk.Button(lhdr, text="+ Добавить", command=self._add_field).pack(side="right", padx=2)
        ttk.Button(lhdr, text="Копировать", command=self._copy_field).pack(side="right", padx=2)
        ttk.Button(lhdr, text="Удалить", style="Danger.TButton", command=self._delete_field).pack(side="right", padx=2)

        cols = ("id", "type", "roi", "conf")
        self.fields_tree = ttk.Treeview(list_card, columns=cols, show="headings", height=9)
        self.fields_tree.heading("id", text="ID поля")
        self.fields_tree.heading("type", text="Тип")
        self.fields_tree.heading("roi", text="ROI [x1, y1, x2, y2]")
        self.fields_tree.heading("conf", text="Мин. увер.")
        self.fields_tree.column("id", width=110)
        self.fields_tree.column("type", width=105)
        self.fields_tree.column("roi", width=160)
        self.fields_tree.column("conf", width=80, anchor="center")
        self.fields_tree.pack(fill="both", expand=True)
        self.fields_tree.bind("<<TreeviewSelect>>", self._on_tree_select)

        prop_card = ttk.Frame(bottom, style="Card.TFrame", padding=10)
        prop_card.grid(row=0, column=1, sticky="nsew")
        ttk.Label(prop_card, text="Параметры выбранной зоны ROI", style="CardTitle.TLabel").grid(row=0, column=0, columnspan=4, sticky="w", pady=(0, 8))

        ttk.Label(prop_card, text="ID поля:", style="Card.TLabel").grid(row=1, column=0, sticky="w", pady=4)
        ttk.Entry(prop_card, textvariable=self.id_var, width=22).grid(row=1, column=1, sticky="ew", padx=6)
        ttk.Label(prop_card, text="Мин. уверенность:", style="Card.TLabel").grid(row=1, column=2, sticky="w", pady=4)
        ttk.Entry(prop_card, textvariable=self.conf_var, width=10).grid(row=1, column=3, sticky="w", padx=6)

        ttk.Label(prop_card, text="Название:", style="Card.TLabel").grid(row=2, column=0, sticky="w", pady=4)
        ttk.Entry(prop_card, textvariable=self.label_var, width=22).grid(row=2, column=1, columnspan=3, sticky="ew", padx=6)

        ttk.Label(prop_card, text="Тип поля:", style="Card.TLabel").grid(row=3, column=0, sticky="w", pady=4)
        ttk.Combobox(
            prop_card,
            textvariable=self.type_var,
            values=["time", "bvk_flag", "state", "dms_lat", "dms_lon", "dms_course", "height", "warnings", "mode"],
            state="readonly",
            width=20,
        ).grid(row=3, column=1, sticky="ew", padx=6)

        ttk.Label(prop_card, text="X1:", style="Card.TLabel").grid(row=4, column=0, sticky="w", pady=4)
        ttk.Spinbox(prop_card, from_=0, to=self.CANVAS_W, textvariable=self.x1_var, width=8).grid(row=4, column=1, sticky="w", padx=6)
        ttk.Label(prop_card, text="Y1:", style="Card.TLabel").grid(row=4, column=2, sticky="w", pady=4)
        ttk.Spinbox(prop_card, from_=0, to=self.CANVAS_H, textvariable=self.y1_var, width=8).grid(row=4, column=3, sticky="w", padx=6)

        ttk.Label(prop_card, text="X2:", style="Card.TLabel").grid(row=5, column=0, sticky="w", pady=4)
        ttk.Spinbox(prop_card, from_=0, to=self.CANVAS_W, textvariable=self.x2_var, width=8).grid(row=5, column=1, sticky="w", padx=6)
        ttk.Label(prop_card, text="Y2:", style="Card.TLabel").grid(row=5, column=2, sticky="w", pady=4)
        ttk.Spinbox(prop_card, from_=0, to=self.CANVAS_H, textvariable=self.y2_var, width=8).grid(row=5, column=3, sticky="w", padx=6)

        ttk.Button(prop_card, text="Применить параметры к ROI", command=self._apply_form_to_selected).grid(
            row=6, column=0, columnspan=4, sticky="w", pady=(10, 0)
        )
        prop_card.columnconfigure(1, weight=1)

    def _set_bg_from_bgr(self, bgr: np.ndarray) -> None:
        pipeline = self.get_pipeline()
        warped, _stype, _msg = pipeline.detector.detect_and_warp(bgr)
        img = warped if warped is not None else cv2.resize(bgr, (self.CANVAS_W, self.CANVAS_H))
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        self._bg_photo = ImageTk.PhotoImage(Image.fromarray(rgb))
        self._redraw_canvas()

    def _load_bg_image(self) -> None:
        path = filedialog.askopenfilename(
            title="Выберите скриншот пульта ПУ-13 для разметки ROI",
            filetypes=[("Изображения", "*.png *.jpg *.jpeg *.bmp"), ("Все файлы", "*.*")],
        )
        if not path:
            return
        bgr = imread_unicode(Path(path))
        if bgr is None:
            messagebox.showerror("Ошибка", f"Не удалось прочитать изображение:\n{path}")
            return
        self._set_bg_from_bgr(bgr)

    def _grab_live_frame(self) -> None:
        if not self.get_live_frame:
            return
        bgr = self.get_live_frame()
        if bgr is None:
            messagebox.showinfo("Нет кадра", "Сначала запустите источник на вкладке «Испытания (Live)».")
            return
        self._set_bg_from_bgr(bgr)


    def _populate_list(self) -> None:
        for item in self.fields_tree.get_children():
            self.fields_tree.delete(item)
        for idx, fcfg in enumerate(self.config_data.get("fields", [])):
            self.fields_tree.insert(
                "",
                "end",
                iid=str(idx),
                values=(fcfg["id"], fcfg["type"], str(fcfg["roi"]), fcfg.get("min_confidence", 0.55)),
            )

    def _redraw_canvas(self) -> None:
        self.canvas.delete("all")
        if self._bg_photo is not None:
            self.canvas.create_image(0, 0, anchor="nw", image=self._bg_photo)
        else:
            self.canvas.create_line(12, 50, 860, 50, fill="#166534", dash=(4, 2))
            self.canvas.create_line(12, 178, 860, 178, fill="#166534", dash=(4, 2))

        for idx, fcfg in enumerate(self.config_data.get("fields", [])):
            x1, y1, x2, y2 = fcfg["roi"]
            is_sel = idx == self.selected_idx
            color = COLORS["warn"] if is_sel else COLORS["accent"]
            width = 2 if is_sel else 1
            self.canvas.create_rectangle(x1, y1, x2, y2, outline=color, width=width)
            self.canvas.create_text(x1 + 3, max(8, y1 + 8), text=fcfg["id"], fill=color, anchor="w", font=("Consolas", 8, "bold"))
            if is_sel:
                hs = self.HANDLE_SIZE
                self.canvas.create_rectangle(x2 - hs, y2 - hs, x2 + 1, y2 + 1, fill=COLORS["warn"], outline="#000000")

    def _load_selected_to_form(self) -> None:
        if self.selected_idx is None:
            return
        fields = self.config_data.get("fields", [])
        if not (0 <= self.selected_idx < len(fields)):
            return
        fcfg = fields[self.selected_idx]
        self.id_var.set(fcfg.get("id", ""))
        self.label_var.set(fcfg.get("label", ""))
        self.type_var.set(fcfg.get("type", "state"))
        self.conf_var.set(str(fcfg.get("min_confidence", 0.55)))
        x1, y1, x2, y2 = fcfg["roi"]
        self.x1_var.set(x1)
        self.y1_var.set(y1)
        self.x2_var.set(x2)
        self.y2_var.set(y2)

    def _on_tree_select(self, _event=None) -> None:
        sel = self.fields_tree.selection()
        if not sel:
            return
        self.selected_idx = int(sel[0])
        self._load_selected_to_form()
        self._redraw_canvas()

    def _on_mouse_down(self, event) -> None:
        mx, my = event.x, event.y
        fields = self.config_data.get("fields", [])

        if self.selected_idx is not None and 0 <= self.selected_idx < len(fields):
            x1, y1, x2, y2 = fields[self.selected_idx]["roi"]
            if abs(mx - x2) <= self.HANDLE_SIZE + 3 and abs(my - y2) <= self.HANDLE_SIZE + 3:
                self._drag_mode = "resize"
                self._drag_start = (mx, my)
                self._orig_roi = [x1, y1, x2, y2]
                return

        for idx, fcfg in enumerate(fields):
            x1, y1, x2, y2 = fcfg["roi"]
            if x1 <= mx <= x2 and y1 <= my <= y2:
                self.selected_idx = idx
                self.fields_tree.selection_set(str(idx))
                self._load_selected_to_form()
                self._drag_mode = "move"
                self._drag_start = (mx, my)
                self._orig_roi = [x1, y1, x2, y2]
                self._redraw_canvas()
                return

    def _on_mouse_move(self, event) -> None:
        if self._drag_mode is None or self.selected_idx is None:
            return
        dx = event.x - self._drag_start[0]
        dy = event.y - self._drag_start[1]
        x1, y1, x2, y2 = self._orig_roi

        if self._drag_mode == "move":
            w, h = x2 - x1, y2 - y1
            nx1 = max(0, min(self.CANVAS_W - w, x1 + dx))
            ny1 = max(0, min(self.CANVAS_H - h, y1 + dy))
            new_roi = [int(nx1), int(ny1), int(nx1 + w), int(ny1 + h)]
        else:
            nx2 = max(x1 + 10, min(self.CANVAS_W, x2 + dx))
            ny2 = max(y1 + 10, min(self.CANVAS_H, y2 + dy))
            new_roi = [int(x1), int(y1), int(nx2), int(ny2)]

        self.config_data["fields"][self.selected_idx]["roi"] = new_roi
        self._load_selected_to_form()
        self._redraw_canvas()

    def _on_mouse_up(self, _event) -> None:
        if self._drag_mode is not None:
            self._drag_mode = None
            self._populate_list()
            if self.selected_idx is not None:
                self.fields_tree.selection_set(str(self.selected_idx))

    def _apply_form_to_selected(self) -> None:
        if self.selected_idx is None:
            return
        try:
            fcfg = self.config_data["fields"][self.selected_idx]
            fcfg["id"] = self.id_var.get().strip() or fcfg["id"]
            fcfg["label"] = self.label_var.get().strip()
            fcfg["type"] = self.type_var.get().strip() or fcfg["type"]
            fcfg["min_confidence"] = float(self.conf_var.get().replace(",", "."))
            x1, y1, x2, y2 = self.x1_var.get(), self.y1_var.get(), self.x2_var.get(), self.y2_var.get()
            if x2 <= x1 or y2 <= y1:
                raise ValueError("Координаты X2>X1 и Y2>Y1 обязательны.")
            fcfg["roi"] = [int(x1), int(y1), int(x2), int(y2)]
            self._populate_list()
            self.fields_tree.selection_set(str(self.selected_idx))
            self._redraw_canvas()
        except Exception as exc:
            messagebox.showerror("Ошибка параметров", str(exc))

    def _add_field(self) -> None:
        fields = self.config_data.setdefault("fields", [])
        new_id = f"custom_{len(fields) + 1}"
        fields.append(
            {
                "id": new_id,
                "label": "Новое поле",
                "type": "state",
                "roi": [40, 60, 180, 100],
                "min_confidence": 0.55,
            }
        )
        self._populate_list()
        self.selected_idx = len(fields) - 1
        self.fields_tree.selection_set(str(self.selected_idx))
        self._load_selected_to_form()
        self._redraw_canvas()

    def _copy_field(self) -> None:
        if self.selected_idx is None:
            return
        fields = self.config_data.get("fields", [])
        dup = copy.deepcopy(fields[self.selected_idx])
        dup["id"] = f"{dup['id']}_copy"
        dup["roi"] = [min(self.CANVAS_W - 20, dup["roi"][0] + 10), min(self.CANVAS_H - 20, dup["roi"][1] + 10), min(self.CANVAS_W, dup["roi"][2] + 10), min(self.CANVAS_H, dup["roi"][3] + 10)]
        fields.append(dup)
        self._populate_list()
        self.selected_idx = len(fields) - 1
        self.fields_tree.selection_set(str(self.selected_idx))
        self._load_selected_to_form()
        self._redraw_canvas()

    def _delete_field(self) -> None:
        if self.selected_idx is None:
            return
        fields = self.config_data.get("fields", [])
        if 0 <= self.selected_idx < len(fields):
            fields.pop(self.selected_idx)
            self.selected_idx = None
            self._populate_list()
            self._redraw_canvas()

    def _import_json(self) -> None:
        path = filedialog.askopenfilename(title="Импорт конфигурации пульта JSON", filetypes=[("JSON", "*.json")])
        if not path:
            return
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            if "fields" not in data:
                raise ValueError("В файле отсутствует ключ 'fields'.")
            self.config_data = data
            self.selected_idx = None
            self._populate_list()
            self._redraw_canvas()
        except Exception as exc:
            messagebox.showerror("Ошибка импорта", str(exc))

    def _export_json(self) -> None:
        path = filedialog.asksaveasfilename(
            title="Экспорт конфигурации пульта JSON",
            defaultextension=".json",
            initialfile="pu13_panel_export.json",
            filetypes=[("JSON", "*.json")],
        )
        if not path:
            return
        Path(path).write_text(json.dumps(self.config_data, ensure_ascii=False, indent=2), encoding="utf-8")
        messagebox.showinfo("Экспорт", f"Конфигурация сохранена в:\n{path}")

    def _save_and_apply(self) -> None:
        self.config_path.parent.mkdir(parents=True, exist_ok=True)
        self.config_path.write_text(json.dumps(self.config_data, ensure_ascii=False, indent=2), encoding="utf-8")
        self.on_config_applied(copy.deepcopy(self.config_data), self.config_path)
        messagebox.showinfo(
            "Применено",
            f"Конфигурация сохранена в {self.config_path.name} и сразу применена к распознаванию.",
        )
