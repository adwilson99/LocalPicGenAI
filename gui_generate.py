import base64
from datetime import datetime
import json
import os
import re
import subprocess
import threading
import time
import tkinter as tk
from tkinter import messagebox, ttk
import urllib.error
import urllib.request

from PIL import Image, ImageTk
from setup_wizard import SetupWizard
from themes import apply_theme


def load_env_file(env_path: str) -> dict[str, str]:
    values: dict[str, str] = {}
    if not os.path.exists(env_path):
        return values

    with open(env_path, "r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip()
            if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
                val = val[1:-1]
            values[key] = val
    return values


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ENV_PATH = os.path.join(BASE_DIR, ".env")
DEFAULT_ICON_PATH = os.path.join(BASE_DIR, "assets", "icons", "LocalPicGenAI.png")
ENV = load_env_file(ENV_PATH)

PUBLIC_SIZE_OPTIONS = ["1024x1024", "1024x1536", "1536x1024", "auto"]
FALLBACK_PUBLIC_MODELS = [
    "gpt-image-2.6-flare",
    "gpt-image-2.6-sunburst",
    "gpt-image-2.5-flare",
    "gpt-image-2.5-sunburst",
    "gpt-image-2",
]


def get_env_path(key: str, default: str) -> str:
    raw = ENV.get(key) or os.environ.get(key) or default
    return os.path.expanduser(raw)


def get_env_str(key: str, default: str) -> str:
    val = ENV.get(key) or os.environ.get(key)
    return val.strip() if val and val.strip() else default


def get_env_int(key: str, default: int) -> int:
    val = ENV.get(key) or os.environ.get(key)
    if not val:
        return default
    try:
        return int(val.strip())
    except ValueError:
        return default


def load_config():
    global ENV, SD_CLI_PATH, DIFFUSION_MODEL, LLM_ENCODER, VAE_MODEL
    global OUTPUT_DIR, THEME, BACKEND_MODE, GPU_BACKEND
    global PUBLIC_API_BASE_URL, PUBLIC_API_KEY, PUBLIC_IMAGE_MODEL
    global NORMAL_PRESET, PREVIEW_PRESET, ICON_PRESET, SIZE_OPTIONS

    ENV = load_env_file(ENV_PATH)
    SD_CLI_PATH = get_env_path(
        "SD_CLI_PATH",
        "~/Documents/Programming/localIMGgen/stable-diffusion.cpp/build/bin/sd-cli",
    )
    DIFFUSION_MODEL = get_env_path(
        "DIFFUSION_MODEL",
        "~/Documents/Programming/localIMGgen/models/z-image-turbo-Q4_K_M.gguf",
    )
    LLM_ENCODER = get_env_path(
        "LLM_ENCODER",
        "~/Documents/Programming/localIMGgen/models/Qwen3-4B-Q4_K_M.gguf",
    )
    VAE_MODEL = get_env_path(
        "VAE_MODEL",
        "~/Documents/Programming/localIMGgen/models/ae.safetensors",
    )
    OUTPUT_DIR = get_env_path(
        "OUTPUT_DIR",
        "~/Documents/Programming/localIMGgen/outputs",
    )
    THEME = get_env_str("THEME", "slate_light")

    mode_raw = get_env_str("BACKEND_MODE", "local").lower()
    BACKEND_MODE = mode_raw if mode_raw in ("local", "public") else "local"

    gpu_raw = get_env_str("GPU_BACKEND", "vulkan").lower()
    GPU_BACKEND = gpu_raw if gpu_raw in ("cuda", "vulkan", "cpu") else "vulkan"

    PUBLIC_API_BASE_URL = get_env_str(
        "PUBLIC_API_BASE_URL", "https://api.openai.com/v1"
    ).rstrip("/")
    PUBLIC_API_KEY = get_env_str("PUBLIC_API_KEY", "")
    PUBLIC_IMAGE_MODEL = get_env_str("PUBLIC_IMAGE_MODEL", "gpt-image-2.6-flare")

    NORMAL_PRESET = {
        "size": get_env_str("NORMAL_SIZE", "512x512"),
        "steps": get_env_int("NORMAL_STEPS", 5),
        "prefix": get_env_str("NORMAL_PREFIX", "zimage_normal"),
    }
    PREVIEW_PRESET = {
        "size": get_env_str("PREVIEW_SIZE", "384x384"),
        "steps": get_env_int("PREVIEW_STEPS", 3),
        "prefix": get_env_str("PREVIEW_PREFIX", "zimage_preview"),
    }
    ICON_PRESET = {
        "size": get_env_str("ICON_SIZE", "48x48"),
        "steps": get_env_int("ICON_STEPS", 6),
        "prefix": get_env_str("ICON_PREFIX", "localpicgenai_icon"),
    }

    SIZE_OPTIONS = ["48x48", "256x256", "384x384", "512x512", "640x640"]
    for _preset in (NORMAL_PRESET, PREVIEW_PRESET, ICON_PRESET):
        if _preset["size"] not in SIZE_OPTIONS:
            SIZE_OPTIONS.append(_preset["size"])


load_config()

CFG_SCALE = 1.0
SAMPLING_METHOD = "euler"
FLOW_SHIFT = 3
THREADS = os.cpu_count() or 4


def format_elapsed(seconds: float) -> str:
    mins = int(seconds // 60)
    secs = seconds % 60
    return f"{mins:02d}:{secs:04.1f}"


def is_image_model_id(model_id: str) -> bool:
    mid = model_id.strip().lower()
    if not mid:
        return False
    return (
        "image" in mid
        or mid.startswith("dall-e")
        or mid.startswith("gpt-image")
    )


class ZImageGUI:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.geometry("640x820")
        self.root.minsize(540, 690)

        self.app_icon: ImageTk.PhotoImage | None = None
        self.photo_image = None
        self.process = None
        self.is_running = False
        self.start_time = None
        self.timer_job = None
        self.last_elapsed = 0.0
        self.last_image_path: str | None = None
        self._models_fetched_for_key: str | None = None

        self.stages = {}
        self.active_stage_key = None

        self._apply_app_icon()
        self._build_ui()
        self._apply_current_theme()
        self._refresh_backend_ui()
        self._apply_mode()

    def _apply_app_icon(self, icon_path: str = DEFAULT_ICON_PATH):
        if not os.path.isfile(icon_path):
            return
        try:
            pil_img = Image.open(icon_path).convert("RGBA")
            self.app_icon = ImageTk.PhotoImage(pil_img)
            self.root.iconphoto(True, self.app_icon)
        except Exception:
            pass

    def _apply_current_theme(self):
        apply_theme(
            self.root,
            theme_name=THEME,
            extra_labels=[self.status_lbl, self.timer_lbl, self.backend_lbl],
            text_widget=self.prompt_text,
        )

    def _get_selected_public_model(self) -> str:
        chosen = self.model_var.get().strip() if hasattr(self, "model_var") else ""
        if chosen:
            return chosen
        values = list(self.model_combo.cget("values")) if hasattr(self, "model_combo") else []
        if values:
            return str(values[0])
        return PUBLIC_IMAGE_MODEL or FALLBACK_PUBLIC_MODELS[0]

    def _refresh_backend_ui(self):
        is_public = BACKEND_MODE == "public"
        active_model = self._get_selected_public_model()

        if is_public:
            self.root.title(f"AI Image Generator — Public ({active_model})")
            self.backend_var.set(f"Mode: Public AI ({active_model})")
        else:
            self.root.title(
                f"Z-Image Turbo Generator — Local ({GPU_BACKEND.upper()})"
            )
            self.backend_var.set(f"Backend: {GPU_BACKEND.upper()}")

        self.file_label_var.set(f"Folder: {OUTPUT_DIR}")

        if hasattr(self, "mode_frame") and hasattr(self, "model_frame"):
            if is_public:
                self.mode_frame.pack_forget()
                if not self.model_frame.winfo_ismapped():
                    self.model_frame.pack(
                        fill=tk.X, pady=(0, 10), before=self.prompt_frame
                    )
            else:
                self.model_frame.pack_forget()
                if not self.mode_frame.winfo_ismapped():
                    self.mode_frame.pack(
                        fill=tk.X, pady=(0, 10), before=self.prompt_frame
                    )

        if hasattr(self, "normal_rb"):
            self.normal_rb.configure(
                text=f"Normal ({NORMAL_PRESET['size']}, {NORMAL_PRESET['steps']} steps)"
            )
        if hasattr(self, "preview_rb"):
            self.preview_rb.configure(
                text=f"Preview ({PREVIEW_PRESET['size']}, {PREVIEW_PRESET['steps']} steps)"
            )
        if hasattr(self, "icon_rb"):
            self.icon_rb.configure(
                text=f"Icon ({ICON_PRESET['size']}, {ICON_PRESET['steps']} steps)"
            )

        if hasattr(self, "size_combo"):
            if is_public:
                self.size_combo.configure(values=PUBLIC_SIZE_OPTIONS)
                if self.size_var.get().strip() not in PUBLIC_SIZE_OPTIONS:
                    self.size_var.set("1024x1024")
            else:
                self.size_combo.configure(values=SIZE_OPTIONS)
                if self.size_var.get().strip() in PUBLIC_SIZE_OPTIONS:
                    self._apply_mode()

        if hasattr(self, "steps_entry"):
            if is_public:
                self.steps_var.set("1")
                self.steps_entry.configure(state="disabled")
            else:
                self.steps_entry.configure(state="normal")

        if is_public and PUBLIC_API_KEY:
            cache_key = f"{PUBLIC_API_BASE_URL}|{PUBLIC_API_KEY}"
            if self._models_fetched_for_key != cache_key:
                self.refresh_public_models(silent=True)

    def refresh_public_models(self, silent: bool = False):
        if BACKEND_MODE != "public":
            return
        if not PUBLIC_API_KEY:
            self.model_combo.configure(values=FALLBACK_PUBLIC_MODELS)
            self.model_status_var.set("No API key set; showing defaults")
            if not silent:
                messagebox.showwarning(
                    "Missing API Key",
                    "Set PUBLIC_API_KEY in .env or via Setup Wizard to query available models.",
                )
            return

        self.model_status_var.set("Fetching models...")
        if hasattr(self, "refresh_models_btn"):
            self.refresh_models_btn.configure(state=tk.DISABLED)

        base_url = PUBLIC_API_BASE_URL
        api_key = PUBLIC_API_KEY
        preferred = self.model_var.get().strip() or PUBLIC_IMAGE_MODEL

        def _worker():
            models: list[str] = []
            err_text: str | None = None
            try:
                url = f"{base_url}/models"
                req = urllib.request.Request(
                    url,
                    headers={"Authorization": f"Bearer {api_key}"},
                    method="GET",
                )
                with urllib.request.urlopen(req, timeout=20) as resp:
                    data = json.loads(resp.read().decode("utf-8"))

                raw_items = data.get("data") or []
                seen: set[str] = set()
                for item in raw_items:
                    mid = str(item.get("id") or "").strip()
                    if is_image_model_id(mid) and mid not in seen:
                        seen.add(mid)
                        models.append(mid)
            except urllib.error.HTTPError as exc:
                err_text = f"HTTP {exc.code}"
            except Exception as exc:
                err_text = str(exc)

            self.root.after(
                0,
                self._apply_fetched_models,
                f"{base_url}|{api_key}",
                models,
                preferred,
                err_text,
                silent,
            )

        threading.Thread(target=_worker, daemon=True).start()

    def _apply_fetched_models(
        self,
        cache_key: str,
        models: list[str],
        preferred: str,
        err_text: str | None,
        silent: bool,
    ):
        if hasattr(self, "refresh_models_btn"):
            self.refresh_models_btn.configure(state=tk.NORMAL)

        if models:
            self._models_fetched_for_key = cache_key
            self.model_combo.configure(values=models)
            selected = preferred if preferred in models else models[0]
            self.model_var.set(selected)
            self.model_status_var.set(f"{len(models)} image model(s) available")
        else:
            self.model_combo.configure(values=FALLBACK_PUBLIC_MODELS)
            selected = (
                preferred
                if preferred in FALLBACK_PUBLIC_MODELS
                else FALLBACK_PUBLIC_MODELS[0]
            )
            self.model_var.set(selected)
            if err_text:
                self.model_status_var.set(f"Using defaults ({err_text})")
                if not silent:
                    messagebox.showwarning(
                        "Model List Notice",
                        f"Could not list models from API ({err_text}). Using defaults.",
                    )
            else:
                self.model_status_var.set("No image models returned; using defaults")

        self._on_public_model_changed()

    def _on_public_model_changed(self, _event=None):
        if BACKEND_MODE == "public":
            active_model = self._get_selected_public_model()
            self.root.title(f"AI Image Generator — Public ({active_model})")
            self.backend_var.set(f"Mode: Public AI ({active_model})")

    def _build_ui(self):
        main = ttk.Frame(self.root, padding=14)
        main.pack(fill=tk.BOTH, expand=True)

        # Top backend & setup bar
        top_bar = ttk.Frame(main)
        top_bar.pack(fill=tk.X, pady=(0, 8))

        self.backend_var = tk.StringVar(value="")
        self.backend_lbl = ttk.Label(top_bar, textvariable=self.backend_var)
        self.backend_lbl.pack(side=tk.LEFT)

        ttk.Button(
            top_bar,
            text="Setup Wizard",
            command=self.open_setup_wizard,
        ).pack(side=tk.RIGHT)

        # Mode selector (Local AI mode)
        self.mode_frame = ttk.LabelFrame(main, text="Mode", padding=10)
        self.mode_frame.pack(fill=tk.X, pady=(0, 10))

        self.mode_var = tk.StringVar(value="preview")
        self.normal_rb = ttk.Radiobutton(
            self.mode_frame,
            text=f"Normal ({NORMAL_PRESET['size']}, {NORMAL_PRESET['steps']} steps)",
            value="normal",
            variable=self.mode_var,
            command=self._apply_mode,
        )
        self.normal_rb.pack(side=tk.LEFT, padx=(0, 14))

        self.preview_rb = ttk.Radiobutton(
            self.mode_frame,
            text=f"Preview ({PREVIEW_PRESET['size']}, {PREVIEW_PRESET['steps']} steps)",
            value="preview",
            variable=self.mode_var,
            command=self._apply_mode,
        )
        self.preview_rb.pack(side=tk.LEFT, padx=(0, 14))

        self.icon_rb = ttk.Radiobutton(
            self.mode_frame,
            text=f"Icon ({ICON_PRESET['size']}, {ICON_PRESET['steps']} steps)",
            value="icon",
            variable=self.mode_var,
            command=self._apply_mode,
        )
        self.icon_rb.pack(side=tk.LEFT)

        # Model selector (Public / OpenAI mode)
        self.model_frame = ttk.LabelFrame(main, text="OpenAI / Public Model", padding=10)
        self.model_var = tk.StringVar(value=PUBLIC_IMAGE_MODEL)
        self.model_status_var = tk.StringVar(value="")

        ttk.Label(self.model_frame, text="Model:").pack(side=tk.LEFT, padx=(0, 6))
        self.model_combo = ttk.Combobox(
            self.model_frame,
            textvariable=self.model_var,
            values=FALLBACK_PUBLIC_MODELS,
            state="readonly",
            width=26,
        )
        self.model_combo.pack(side=tk.LEFT, padx=(0, 8))
        self.model_combo.bind("<<ComboboxSelected>>", self._on_public_model_changed)

        self.refresh_models_btn = ttk.Button(
            self.model_frame,
            text="Refresh",
            command=lambda: self.refresh_public_models(silent=False),
        )
        self.refresh_models_btn.pack(side=tk.LEFT, padx=(0, 10))

        ttk.Label(self.model_frame, textvariable=self.model_status_var).pack(
            side=tk.LEFT
        )

        # Prompt input
        self.prompt_frame = ttk.LabelFrame(main, text="Prompt", padding=10)
        self.prompt_frame.pack(fill=tk.X, pady=(0, 10))

        self.prompt_text = tk.Text(
            self.prompt_frame, height=3, wrap=tk.WORD, font=("TkDefaultFont", 10)
        )
        self.prompt_text.pack(fill=tk.X)
        self.prompt_text.insert("1.0", "a beautiful sunset on a tropical beach")

        # Dimensions & steps
        opts_frame = ttk.LabelFrame(main, text="Generation Settings", padding=10)
        opts_frame.pack(fill=tk.X, pady=(0, 10))

        ttk.Label(opts_frame, text="Dimensions:").grid(
            row=0, column=0, sticky=tk.W, padx=(0, 6)
        )
        self.size_var = tk.StringVar(value=PREVIEW_PRESET["size"])
        self.size_combo = ttk.Combobox(
            opts_frame,
            textvariable=self.size_var,
            values=SIZE_OPTIONS,
            state="readonly",
            width=12,
        )
        self.size_combo.grid(row=0, column=1, padx=(0, 18))

        ttk.Label(opts_frame, text="Steps:").grid(
            row=0, column=2, sticky=tk.W, padx=(0, 6)
        )
        self.steps_var = tk.StringVar(value=str(PREVIEW_PRESET["steps"]))
        self.steps_entry = ttk.Entry(opts_frame, textvariable=self.steps_var, width=6)
        self.steps_entry.grid(row=0, column=3)

        # Action buttons & timer
        btn_frame = ttk.Frame(main)
        btn_frame.pack(fill=tk.X, pady=(0, 10))

        self.generate_btn = ttk.Button(
            btn_frame,
            text="Generate Image",
            style="Accent.TButton",
            command=self.start_generation,
        )
        self.generate_btn.pack(side=tk.LEFT)

        self.cancel_btn = ttk.Button(
            btn_frame, text="Stop", command=self.stop_generation, state=tk.DISABLED
        )
        self.cancel_btn.pack(side=tk.LEFT, padx=(8, 0))

        self.timer_var = tk.StringVar(value="Elapsed: 00:00.0")
        self.timer_lbl = ttk.Label(btn_frame, textvariable=self.timer_var)
        self.timer_lbl.pack(side=tk.RIGHT, padx=(12, 0))

        self.status_var = tk.StringVar(value="Ready")
        self.status_lbl = ttk.Label(btn_frame, textvariable=self.status_var)
        self.status_lbl.pack(side=tk.RIGHT)

        # Progress & result container
        self.display_frame = ttk.LabelFrame(main, text="Output", padding=10)
        self.display_frame.pack(fill=tk.BOTH, expand=True)

        output_actions = ttk.Frame(self.display_frame)
        output_actions.pack(fill=tk.X, pady=(0, 6))

        self.view_btn = ttk.Button(
            output_actions,
            text="View Image",
            command=self.view_image,
            state=tk.DISABLED,
        )
        self.view_btn.pack(side=tk.LEFT)

        self.open_folder_btn = ttk.Button(
            output_actions,
            text="Open Folder",
            command=self.open_output_folder,
        )
        self.open_folder_btn.pack(side=tk.LEFT, padx=(8, 0))

        self.file_label_var = tk.StringVar(value=f"Folder: {OUTPUT_DIR}")
        ttk.Label(
            output_actions, textvariable=self.file_label_var, anchor=tk.E
        ).pack(side=tk.RIGHT)

        self.progress_container = ttk.Frame(self.display_frame)

        stage_defs = [
            ("conditioning", "Conditioning:"),
            ("denoising", "Denoising steps:"),
            ("vae", "VAE decode:"),
        ]
        for idx, (key, label_text) in enumerate(stage_defs):
            row_frame = ttk.Frame(self.progress_container)
            row_frame.pack(fill=tk.X, pady=(8 if idx == 0 else 6, 4))
            row_frame.columnconfigure(1, weight=1)

            lbl = ttk.Label(row_frame, text=label_text, width=16)
            lbl.grid(row=0, column=0, sticky=tk.W, padx=(0, 8))

            bar = ttk.Progressbar(row_frame, mode="determinate", maximum=100)
            bar.grid(row=0, column=1, sticky=tk.EW)

            detail_var = tk.StringVar(value="Waiting")
            detail_lbl = ttk.Label(
                row_frame, textvariable=detail_var, width=16, anchor=tk.E
            )
            detail_lbl.grid(row=0, column=2, sticky=tk.E, padx=(8, 0))

            self.stages[key] = {
                "bar": bar,
                "detail_var": detail_var,
            }

        self.image_label = ttk.Label(self.display_frame, anchor=tk.CENTER)
        self.image_label.pack(fill=tk.BOTH, expand=True)

    def open_setup_wizard(self):
        if self.is_running:
            messagebox.showinfo(
                "Busy", "Please wait for the current generation to finish first."
            )
            return

        win = tk.Toplevel(self.root)
        if self.app_icon is not None:
            try:
                win.iconphoto(False, self.app_icon)
            except Exception:
                pass

        def _after_wizard():
            load_config()
            self._models_fetched_for_key = None
            if hasattr(self, "model_var"):
                self.model_var.set(PUBLIC_IMAGE_MODEL)
            self._apply_current_theme()
            self._refresh_backend_ui()
            self._apply_mode()
            win.destroy()

        SetupWizard(win, on_complete=_after_wizard)

    def _apply_mode(self):
        if BACKEND_MODE == "public":
            if self.size_var.get().strip() not in PUBLIC_SIZE_OPTIONS:
                self.size_var.set("1024x1024")
            self.steps_var.set("1")
            if hasattr(self, "steps_entry"):
                self.steps_entry.configure(state="disabled")
            return

        mode = self.mode_var.get()
        if mode == "preview":
            preset = PREVIEW_PRESET
        elif mode == "icon":
            preset = ICON_PRESET
        else:
            preset = NORMAL_PRESET
        self.size_var.set(preset["size"])
        self.steps_var.set(str(preset["steps"]))
        if hasattr(self, "steps_entry"):
            self.steps_entry.configure(state="normal")

    def _open_with_xdg(self, target_path: str):
        try:
            subprocess.Popen(
                ["xdg-open", target_path],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except OSError as exc:
            messagebox.showerror("Open Failed", f"Could not open {target_path}:\n{exc}")

    def view_image(self):
        if self.last_image_path and os.path.exists(self.last_image_path):
            self._open_with_xdg(self.last_image_path)

    def open_output_folder(self):
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        self._open_with_xdg(OUTPUT_DIR)

    def _reset_stages(self):
        self.active_stage_key = None
        for stage in self.stages.values():
            stage["bar"].stop()
            stage["bar"].configure(mode="determinate", maximum=100, value=0)
            stage["detail_var"].set("Waiting")

    def _complete_stage(self, key: str):
        stage = self.stages[key]
        stage["bar"].stop()
        stage["bar"].configure(mode="determinate", maximum=100, value=100)
        stage["detail_var"].set("Done")

    def _set_stage(
        self,
        key: str,
        value: float,
        detail: str,
        indeterminate: bool = False,
    ):
        if self.active_stage_key and self.active_stage_key != key:
            self._complete_stage(self.active_stage_key)

        self.active_stage_key = key
        stage = self.stages[key]
        bar = stage["bar"]

        if indeterminate:
            bar.configure(mode="indeterminate")
            bar.start(12)
        else:
            bar.stop()
            bar.configure(mode="determinate", maximum=100)
            bar["value"] = max(0.0, min(100.0, value))

        stage["detail_var"].set(detail)

    def _show_progress_view(self):
        self.image_label.pack_forget()
        if not self.progress_container.winfo_ismapped():
            self.progress_container.pack(fill=tk.BOTH, expand=True)

    def _show_image_view(self, image_path: str):
        for stage in self.stages.values():
            stage["bar"].stop()
        self.progress_container.pack_forget()
        self.image_label.pack(fill=tk.BOTH, expand=True)

        img = Image.open(image_path)
        self.root.update_idletasks()
        max_w = max(self.image_label.winfo_width() - 10, 200)
        max_h = max(self.image_label.winfo_height() - 10, 200)
        resample = (
            Image.Resampling.NEAREST
            if max(img.size) <= 64
            else Image.Resampling.LANCZOS
        )
        img.thumbnail((max_w, max_h), resample)

        self.photo_image = ImageTk.PhotoImage(img)
        self.image_label.configure(image=self.photo_image, text="")

    def _update_timer(self):
        if not self.is_running or self.start_time is None:
            return
        elapsed = time.perf_counter() - self.start_time
        self.last_elapsed = elapsed
        self.timer_var.set(f"Elapsed: {format_elapsed(elapsed)}")
        self.timer_job = self.root.after(100, self._update_timer)

    def _stop_timer(self):
        if self.timer_job is not None:
            self.root.after_cancel(self.timer_job)
            self.timer_job = None
        if self.start_time is not None:
            self.last_elapsed = time.perf_counter() - self.start_time
            self.timer_var.set(f"Total time: {format_elapsed(self.last_elapsed)}")

    def start_generation(self):
        if self.is_running:
            return

        # Re-read .env on each run in case the user edited it manually
        load_config()
        self._refresh_backend_ui()

        prompt = self.prompt_text.get("1.0", tk.END).strip()
        if not prompt:
            messagebox.showwarning("Missing Prompt", "Please enter an image prompt.")
            return

        size_str = self.size_var.get().strip()
        if BACKEND_MODE == "public":
            if size_str not in PUBLIC_SIZE_OPTIONS:
                messagebox.showerror(
                    "Invalid Size",
                    "Select a supported size: 1024x1024, 1024x1536, 1536x1024, or auto.",
                )
                return
            width, height = 1024, 1024
            steps = 1
        else:
            try:
                w_str, h_str = re.split(r"[x*]", size_str.lower(), maxsplit=1)
                width = int(w_str)
                height = int(h_str)
                steps = int(self.steps_var.get())
                if width <= 0 or height <= 0 or steps <= 0:
                    raise ValueError
            except ValueError:
                messagebox.showerror(
                    "Invalid Settings",
                    "Select valid dimensions (e.g. 48x48 or 384x384) and a positive integer for steps.",
                )
                return

        if BACKEND_MODE == "public" and not PUBLIC_API_KEY:
            messagebox.showerror(
                "Missing API Key",
                "PUBLIC_API_KEY is not set in .env. Run Setup Wizard or add your key to .env.",
            )
            return

        os.makedirs(OUTPUT_DIR, exist_ok=True)
        mode = self.mode_var.get()
        if mode == "preview":
            prefix = PREVIEW_PRESET["prefix"]
        elif mode == "icon":
            prefix = ICON_PRESET["prefix"]
        else:
            prefix = NORMAL_PRESET["prefix"]

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_file = os.path.join(OUTPUT_DIR, f"{prefix}_{timestamp}.png")

        self.is_running = True
        self.start_time = time.perf_counter()
        self.last_elapsed = 0.0
        self.generate_btn.config(state=tk.DISABLED)
        self.cancel_btn.config(state=tk.NORMAL)
        self.status_var.set("Generating...")
        self.file_label_var.set(f"Saving: {os.path.basename(output_file)}")
        self.timer_var.set("Elapsed: 00:00.0")

        self._reset_stages()
        self._show_progress_view()
        self._set_stage("conditioning", 15.0, "Loading...", True)
        self._update_timer()

        if BACKEND_MODE == "public":
            selected_model = self._get_selected_public_model()
            threading.Thread(
                target=self._run_public_worker,
                args=(prompt, size_str, selected_model, output_file),
                daemon=True,
            ).start()
            return

        cmd = [
            SD_CLI_PATH,
            "--diffusion-model",
            DIFFUSION_MODEL,
            "--llm",
            LLM_ENCODER,
            "--vae",
            VAE_MODEL,
            "-p",
            prompt,
            "-o",
            output_file,
            "-W",
            str(width),
            "-H",
            str(height),
            "--steps",
            str(steps),
            "--cfg-scale",
            str(CFG_SCALE),
            "--sampling-method",
            SAMPLING_METHOD,
            "--flow-shift",
            str(FLOW_SHIFT),
            "-t",
            str(THREADS),
            "--vae-tiling",
        ]

        # Only enable diffusion flash-attn on GPU backends; always allow CPU offload
        if GPU_BACKEND in ("vulkan", "cuda"):
            cmd.extend(["--flash-attn", "off,diffusion=on"])
        if GPU_BACKEND in ("vulkan", "cpu"):
            cmd.append("--offload-to-cpu")

        threading.Thread(
            target=self._run_local_worker,
            args=(cmd, steps, output_file, GPU_BACKEND),
            daemon=True,
        ).start()

    def stop_generation(self):
        if self.process and self.process.poll() is None:
            self.process.terminate()
            self.status_var.set("Stopping...")

    def _build_backend_env(self, backend: str) -> dict[str, str]:
        child_env = os.environ.copy()
        if backend == "cpu":
            # Prevent Vulkan ICDs and CUDA GPUs from being used when CPU mode is selected
            child_env["VK_ICD_FILENAMES"] = "/dev/null"
            child_env["CUDA_VISIBLE_DEVICES"] = ""
        elif backend == "cuda":
            child_env["VK_ICD_FILENAMES"] = "/dev/null"
        return child_env

    def _run_public_worker(
        self, prompt: str, api_size: str, model_id: str, output_file: str
    ):
        try:
            self.root.after(0, self._set_stage, "conditioning", 50.0, "Sending...", True)
            url = f"{PUBLIC_API_BASE_URL}/images/generations"
            payload = {
                "model": model_id,
                "prompt": prompt,
                "size": api_size,
            }
            req = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {PUBLIC_API_KEY}",
                },
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=120) as resp:
                body = json.loads(resp.read().decode("utf-8"))

            self.root.after(0, self._complete_stage, "conditioning")
            self.root.after(0, self._complete_stage, "denoising")
            self.root.after(0, self._set_stage, "vae", 60.0, "Saving...", True)

            item = (body.get("data") or [{}])[0]
            if item.get("b64_json"):
                img_bytes = base64.b64decode(item["b64_json"])
            elif item.get("url"):
                with urllib.request.urlopen(item["url"], timeout=120) as img_resp:
                    img_bytes = img_resp.read()
            else:
                raise RuntimeError("API response contained neither b64_json nor url.")

            with open(output_file, "wb") as f:
                f.write(img_bytes)

            self.root.after(0, self._on_finished, 0, output_file, None)
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            self.root.after(
                0, self._on_finished, -1, output_file, f"HTTP {exc.code}: {detail}"
            )
        except Exception as exc:
            self.root.after(0, self._on_finished, -1, output_file, str(exc))

    def _run_local_worker(
        self, cmd: list[str], total_steps: int, output_file: str, backend: str
    ):
        step_re = re.compile(r"\|\s*(\d+)/(\d+)\s*-\s*[^|\r\n]*s/it")
        phase = "conditioning"
        exit_code = -1
        child_env = self._build_backend_env(backend)

        try:
            self.process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                env=child_env,
            )
            assert self.process.stdout is not None
            for line in self.process.stdout:
                line = line.strip()
                if "computing condition graph" in line:
                    phase = "conditioning"
                    self.root.after(
                        0, self._set_stage, "conditioning", 75.0, "Encoding...", False
                    )
                elif "sampling started" in line:
                    phase = "denoising"
                    self.root.after(0, self._complete_stage, "conditioning")
                    self.root.after(
                        0,
                        self._set_stage,
                        "denoising",
                        0.0,
                        f"0/{total_steps}...",
                        False,
                    )
                elif "computing vae decode graph" in line:
                    phase = "vae"
                    self.root.after(0, self._complete_stage, "denoising")
                    self.root.after(
                        0, self._set_stage, "vae", 20.0, "Decoding...", True
                    )
                elif "loading " not in line:
                    match = step_re.search(line)
                    if match:
                        cur, tot = int(match.group(1)), int(match.group(2))
                        tot = max(tot, 1)
                        pct = (cur / tot) * 100.0
                        if phase == "denoising":
                            self.root.after(
                                0,
                                self._set_stage,
                                "denoising",
                                pct,
                                f"{cur}/{tot}...",
                                False,
                            )
                        elif phase == "vae":
                            self.root.after(
                                0,
                                self._set_stage,
                                "vae",
                                pct,
                                f"Tile {cur}/{tot}...",
                                False,
                            )

            exit_code = self.process.wait()
        except Exception as exc:
            self.root.after(0, self._on_finished, -1, output_file, str(exc))
            return

        self.root.after(0, self._on_finished, exit_code, output_file, None)

    def _on_finished(self, exit_code: int, output_file: str, error_msg: str | None):
        self._stop_timer()
        self.is_running = False
        self.process = None
        self.generate_btn.config(state=tk.NORMAL)
        self.cancel_btn.config(state=tk.DISABLED)

        if error_msg:
            for stage in self.stages.values():
                stage["bar"].stop()
            self.status_var.set("Error")
            messagebox.showerror("Execution Error", error_msg)
        elif exit_code == 0 and os.path.exists(output_file):
            self.last_image_path = output_file
            self.view_btn.config(state=tk.NORMAL)
            self.file_label_var.set(os.path.basename(output_file))
            self._complete_stage("conditioning")
            self._complete_stage("denoising")
            self._complete_stage("vae")
            elapsed_str = format_elapsed(self.last_elapsed)
            self.status_var.set(f"Done in {elapsed_str}")
            self._show_image_view(output_file)
        else:
            for stage in self.stages.values():
                stage["bar"].stop()
            self.status_var.set(f"Stopped / Failed (exit {exit_code})")


if __name__ == "__main__":
    root = tk.Tk(className="LocalPicGenAI")
    app = ZImageGUI(root)

    if not os.path.exists(ENV_PATH):
        root.withdraw()
        wizard_root = tk.Toplevel(root)

        def _launch_main():
            wizard_root.destroy()
            load_config()
            app._apply_current_theme()
            app._refresh_backend_ui()
            app._apply_mode()
            root.deiconify()

        SetupWizard(wizard_root, on_complete=_launch_main)

    root.mainloop()