import tkinter as tk
from tkinter import ttk

PALETTES = {
    "slate_light": {
        "bg": "#f4f6f8",
        "surface": "#ffffff",
        "text": "#1e293b",
        "muted": "#475569",
        "border": "#cbd5e1",
        "accent": "#2563eb",
        "accent_hover": "#1d4ed8",
        "accent_disabled": "#93c5fd",
        "btn_hover": "#e2e8f0",
        "btn_disabled": "#f1f5f9",
        "text_disabled": "#94a3b8",
        "trough": "#e2e8f0",
    },
    "slate_dark": {
        "bg": "#0f172a",
        "surface": "#1e293b",
        "text": "#f1f5f9",
        "muted": "#94a3b8",
        "border": "#334155",
        "accent": "#3b82f6",
        "accent_hover": "#2563eb",
        "accent_disabled": "#1e3a8a",
        "btn_hover": "#334155",
        "btn_disabled": "#1e293b",
        "text_disabled": "#64748b",
        "trough": "#0f172a",
    },
}


def apply_theme(root: tk.Tk, theme_name: str = "slate_light", extra_labels=None, text_widget=None):
    palette = PALETTES.get(theme_name, PALETTES["slate_light"])

    style = ttk.Style(root)
    if "clam" in style.theme_names():
        style.theme_use("clam")

    bg = palette["bg"]
    surface = palette["surface"]
    text = palette["text"]
    muted = palette["muted"]
    border = palette["border"]
    accent = palette["accent"]
    accent_hover = palette["accent_hover"]

    root.configure(bg=bg)

    style.configure(
        ".",
        background=bg,
        foreground=text,
        font=("TkDefaultFont", 10),
    )
    style.configure("TFrame", background=bg)
    style.configure(
        "TLabelframe",
        background=surface,
        bordercolor=border,
        relief="solid",
        borderwidth=1,
    )
    style.configure(
        "TLabelframe.Label",
        background=surface,
        foreground=text,
        font=("TkDefaultFont", 10, "bold"),
    )
    style.configure("TLabel", background=surface, foreground=text)
    style.configure("TRadiobutton", background=surface, foreground=text)
    style.map(
        "TRadiobutton",
        background=[("active", surface)],
        foreground=[("active", text)],
    )
    style.configure(
        "TEntry",
        fieldbackground=surface,
        foreground=text,
        bordercolor=border,
        insertcolor=text,
    )
    style.configure(
        "TCombobox",
        fieldbackground=surface,
        foreground=text,
        bordercolor=border,
        arrowcolor=text,
    )
    style.map(
        "TCombobox",
        fieldbackground=[("readonly", surface)],
        foreground=[("readonly", text)],
        selectbackground=[("readonly", accent)],
        selectforeground=[("readonly", "#ffffff")],
    )

    style.configure(
        "TButton",
        background=surface,
        foreground=text,
        bordercolor=border,
        padding=(12, 6),
    )
    style.map(
        "TButton",
        background=[
            ("active", palette["btn_hover"]),
            ("disabled", palette["btn_disabled"]),
        ],
        foreground=[("disabled", palette["text_disabled"])],
    )

    style.configure(
        "Accent.TButton",
        background=accent,
        foreground="#ffffff",
        bordercolor=accent,
        padding=(14, 6),
    )
    style.map(
        "Accent.TButton",
        background=[
            ("active", accent_hover),
            ("disabled", palette["accent_disabled"]),
        ],
        foreground=[("disabled", "#e2e8f0")],
    )

    style.configure(
        "Horizontal.TProgressbar",
        troughcolor=palette["trough"],
        background=accent,
        bordercolor=border,
        thickness=14,
    )

    if extra_labels:
        for lbl in extra_labels:
            lbl.configure(background=bg, foreground=muted)

    if text_widget is not None:
        text_widget.configure(
            bg=surface,
            fg=text,
            insertbackground=text,
            highlightbackground=border,
            highlightcolor=accent,
            relief="solid",
            borderwidth=1,
            padx=6,
            pady=6,
        )