from __future__ import annotations

from pathlib import Path
from typing import Optional
import tkinter as tk
from tkinter import messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

from backend.app.ingestion.frame_source import imread_unicode

COLORS = {
    "bg": "#0f172a",       
    "panel": "#1e293b",      
    "panel_alt": "#273449", 
    "border": "#334155",
    "fg": "#e2e8f0",        
    "muted": "#94a3b8",     
    "accent": "#22c55e",     
    "accent_dark": "#15803d",
    "info": "#38bdf8",
    "warn": "#f59e0b",      
    "error": "#ef4444",       
}

FONT_UI = ("Segoe UI", 10)
FONT_UI_BOLD = ("Segoe UI", 10, "bold")
FONT_TITLE = ("Segoe UI", 13, "bold")
FONT_MONO = ("Consolas", 10)
FONT_KPI = ("Segoe UI", 18, "bold")


def apply_dark_theme(root: tk.Tk) -> ttk.Style:
    root.configure(bg=COLORS["bg"])
    style = ttk.Style(root)
    try:
        style.theme_use("clam")
    except tk.TclError:
        pass

    style.configure(".", background=COLORS["bg"], foreground=COLORS["fg"], font=FONT_UI)
    style.configure("TFrame", background=COLORS["bg"])
    style.configure("Card.TFrame", background=COLORS["panel"], relief="flat")
    style.configure("TLabel", background=COLORS["bg"], foreground=COLORS["fg"], font=FONT_UI)
    style.configure("Card.TLabel", background=COLORS["panel"], foreground=COLORS["fg"], font=FONT_UI)
    style.configure("Muted.TLabel", background=COLORS["panel"], foreground=COLORS["muted"], font=("Segoe UI", 9))
    style.configure("Title.TLabel", background=COLORS["bg"], foreground=COLORS["accent"], font=FONT_TITLE)
    style.configure("CardTitle.TLabel", background=COLORS["panel"], foreground=COLORS["accent"], font=FONT_UI_BOLD)

    style.configure(
        "TButton",
        background=COLORS["panel_alt"],
        foreground=COLORS["fg"],
        borderwidth=1,
        focusthickness=0,
        padding=(10, 5),
        font=FONT_UI,
    )
    style.map(
        "TButton",
        background=[("active", COLORS["border"]), ("disabled", COLORS["bg"])],
        foreground=[("disabled", COLORS["muted"])],
    )

    style.configure(
        "Accent.TButton",
        background=COLORS["accent_dark"],
        foreground="#ffffff",
        font=FONT_UI_BOLD,
        padding=(12, 6),
    )
    style.map("Accent.TButton", background=[("active", COLORS["accent"])])

    style.configure(
        "Danger.TButton",
        background="#991b1b",
        foreground="#ffffff",
        font=FONT_UI_BOLD,
        padding=(10, 5),
    )
    style.map("Danger.TButton", background=[("active", COLORS["error"])])

    style.configure("TNotebook", background=COLORS["bg"], borderwidth=0)
    style.configure(
        "TNotebook.Tab",
        background=COLORS["panel"],
        foreground=COLORS["muted"],
        padding=(14, 7),
        font=FONT_UI_BOLD,
    )
    style.map(
        "TNotebook.Tab",
        background=[("selected", COLORS["panel_alt"])],
        foreground=[("selected", COLORS["accent"])],
    )

    style.configure(
        "Treeview",
        background=COLORS["panel"],
        foreground=COLORS["fg"],
        fieldbackground=COLORS["panel"],
        rowheight=24,
        font=FONT_UI,
        borderwidth=0,
    )
    style.configure(
        "Treeview.Heading",
        background=COLORS["panel_alt"],
        foreground=COLORS["fg"],
        font=FONT_UI_BOLD,
        relief="flat",
    )
    style.map("Treeview", background=[("selected", "#1d4ed8")], foreground=[("selected", "#ffffff")])

    style.configure(
        "TCombobox",
        fieldbackground=COLORS["panel_alt"],
        background=COLORS["panel_alt"],
        foreground=COLORS["fg"],
    )
    style.configure(
        "TEntry",
        fieldbackground=COLORS["panel_alt"],
        foreground=COLORS["fg"],
        insertcolor=COLORS["fg"],
    )
    style.configure("TCheckbutton", background=COLORS["panel"], foreground=COLORS["fg"])
    style.configure("Horizontal.TProgressbar", troughcolor=COLORS["panel"], background=COLORS["accent"])
    return style


def bgr_to_photoimage(bgr_img: np.ndarray, max_w: int, max_h: int) -> ImageTk.PhotoImage:
    rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    scale = min(max_w / max(1, w), max_h / max(1, h), 1.5)
    new_w, new_h = max(1, int(w * scale)), max(1, int(h * scale))
    pil_img = Image.fromarray(rgb).resize((new_w, new_h), Image.Resampling.LANCZOS)
    return ImageTk.PhotoImage(pil_img)


def show_evidence_dialog(parent: tk.Misc, evidence_path: Optional[str], title: str = "Кадр-доказательство", details: str = "") -> None:
    if not evidence_path or not Path(evidence_path).exists():
        messagebox.showinfo("Кадр-доказательство", "Для выбранной записи кадр-доказательство отсутствует.", parent=parent)
        return

    img = imread_unicode(Path(evidence_path))
    if img is None:
        messagebox.showerror("Ошибка", f"Не удалось открыть изображение:\n{evidence_path}", parent=parent)
        return

    win = tk.Toplevel(parent)
    win.title(title)
    win.configure(bg=COLORS["bg"])
    win.geometry("960x420")
    win.transient(parent.winfo_toplevel())

    hdr = ttk.Frame(win, style="Card.TFrame", padding=10)
    hdr.pack(fill="x", padx=10, pady=(10, 6))
    ttk.Label(hdr, text=title, style="CardTitle.TLabel").pack(anchor="w")
    if details:
        ttk.Label(hdr, text=details, style="Card.TLabel", wraplength=900).pack(anchor="w", pady=(4, 0))
    ttk.Label(hdr, text=f"Файл: {evidence_path}", style="Muted.TLabel").pack(anchor="w", pady=(2, 0))

    photo = bgr_to_photoimage(img, max_w=920, max_h=300)
    lbl = tk.Label(win, image=photo, bg="#000000", bd=1, relief="solid")
    lbl.image = photo  # удерживаем ссылку от GC
    lbl.pack(padx=10, pady=6)

    ttk.Button(win, text="Закрыть", command=win.destroy).pack(pady=(0, 10))
