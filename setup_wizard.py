import ctypes
import glob
import io
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import traceback
import urllib.error
import urllib.request

from themes import apply_theme

DEFAULT_REPO_URL = "https://github.com/adwilson99/localIMGgen.git"
APP_FILES = [
    "LocalPicGenAI.py",
    "gui_generate.py",
    "setup_wizard.py",
    "themes.py",
    "generate.py",
    "generateimg.py",
    "requirements.txt",
    "README.md",
    "LICENSE.md",
]


class _LogStreamWriter(io.TextIOBase):
    """Forward stream writes to the wizard log box safely from any thread."""

    def __init__(self, append_fn, root: tk.Tk, fallback_stream=None, is_error: bool = False):
        super().__init__()
        self._append_fn = append_fn
        self._root = root
        self._fallback = fallback_stream
        self._is_error = is_error
        self._buf = ""

    def write(self, s: str) -> int:
        if not s:
            return 0
        if self._fallback is not None:
            try:
                self._fallback.write(s)
            except Exception:
                pass
        self._buf += s
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            clean = line.rstrip("\r")
            if clean:
                try:
                    self._root.after(0, self._append_fn, clean, self._is_error)
                except Exception:
                    pass
        return len(s)

    def flush(self):
        if self._fallback is not None:
            try:
                self._fallback.flush()
            except Exception:
                pass
        if self._buf.strip():
            clean = self._buf.rstrip("\r\n")
            self._buf = ""
            try:
                self._root.after(0, self._append_fn, clean, self._is_error)
            except Exception:
                pass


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


def save_env_file(env_path: str, updates: dict[str, str]):
    lines: list[str] = []
    seen_keys: set[str] = set()

    if os.path.exists(env_path):
        with open(env_path, "r", encoding="utf-8") as f:
            for raw_line in f:
                stripped = raw_line.strip()
                if stripped and not stripped.startswith("#") and "=" in stripped:
                    key, _ = stripped.split("=", 1)
                    key = key.strip()
                    if key in updates:
                        lines.append(f"{key}={updates[key]}\n")
                        seen_keys.add(key)
                        continue
                lines.append(raw_line if raw_line.endswith("\n") else raw_line + "\n")

    if lines and not lines[-1].endswith("\n"):
        lines[-1] += "\n"

    missing = [k for k in updates if k not in seen_keys]
    if missing:
        if lines and lines[-1].strip() != "":
            lines.append("\n")
        lines.append("# --- WIZARD CONFIGURATION ---\n")
        for key in missing:
            lines.append(f"{key}={updates[key]}\n")

    target_dir = os.path.dirname(os.path.abspath(env_path))
    os.makedirs(target_dir, exist_ok=True)
    with open(env_path, "w", encoding="utf-8") as f:
        f.writelines(lines)


def detect_gpu_backend() -> tuple[str, str]:
    """Detect best available Linux backend in priority order: cuda -> vulkan -> cpu."""
    if shutil.which("nvidia-smi"):
        try:
            res = subprocess.run(
                ["nvidia-smi", "-L"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=5,
            )
            if res.returncode == 0 and res.stdout.strip():
                first_gpu = res.stdout.strip().splitlines()[0]
                return "cuda", f"Detected CUDA GPU via nvidia-smi: {first_gpu}"
        except Exception:
            pass

    has_vulkan_lib = False
    for lib_name in ("libvulkan.so.1", "libvulkan.so"):
        try:
            ctypes.CDLL(lib_name)
            has_vulkan_lib = True
            break
        except OSError:
            continue

    icd_files = glob.glob("/usr/share/vulkan/icd.d/*.json") + glob.glob(
        "/etc/vulkan/icd.d/*.json"
    )
    has_vulkaninfo = bool(shutil.which("vulkaninfo"))

    if has_vulkan_lib or icd_files or has_vulkaninfo:
        if has_vulkaninfo:
            try:
                res = subprocess.run(
                    ["vulkaninfo", "--summary"],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    timeout=6,
                )
                if res.returncode == 0:
                    return (
                        "vulkan",
                        "Detected Vulkan runtime & ICD support (RADV / Mesa / GPU driver).",
                    )
            except Exception:
                pass
        if has_vulkan_lib or icd_files:
            return (
                "vulkan",
                "Detected Vulkan library/ICD files on system.",
            )

    return (
        "cpu",
        "No CUDA or Vulkan device detected; falling back to CPU execution.",
    )


def get_default_install_dir() -> str:
    """Resolve default writable directory for LocalPicGenAI app + user data."""
    for env_key in ("LOCALPICGENAI_DATA_DIR", "XDG_DATA_HOME"):
        raw = os.environ.get(env_key, "").strip()
        if raw:
            p = Path(os.path.expanduser(raw))
            return str(p if p.name == "LocalPicGenAI" else p / "LocalPicGenAI")

    xdg_default = Path.home() / ".local" / "share" / "LocalPicGenAI"
    return str(xdg_default)


def build_paths_for_dir(data_dir: str) -> dict[str, str]:
    sd_cpp_dir = os.path.join(data_dir, "stable-diffusion.cpp")
    sd_cli_path = os.path.join(sd_cpp_dir, "build", "bin", "sd-cli")
    return {
        "data_dir": data_dir,
        "env_path": os.path.join(data_dir, ".env"),
        "models_dir": os.path.join(data_dir, "models"),
        "output_dir": os.path.join(data_dir, "outputs"),
        "sd_cpp_dir": sd_cpp_dir,
        "sd_cli_path": sd_cli_path,
        "venv_dir": os.path.join(data_dir, ".venv"),
    }


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_PATHS = build_paths_for_dir(get_default_install_dir())

MODEL_DOWNLOADS = [
    {
        "env_key": "DIFFUSION_MODEL",
        "filename": "z-image-turbo-Q4_K_M.gguf",
        "url": "https://huggingface.co/unsloth/Z-Image-Turbo-GGUF/resolve/main/z-image-turbo-Q4_K_M.gguf",
        "label": "Z-Image Turbo Diffusion (Q4_K_M)",
    },
    {
        "env_key": "LLM_ENCODER",
        "filename": "Qwen3-4B-Q4_K_M.gguf",
        "url": "https://huggingface.co/unsloth/Qwen3-4B-GGUF/resolve/main/Qwen3-4B-Q4_K_M.gguf",
        "label": "Qwen3-4B Text Encoder (Q4_K_M)",
    },
    {
        "env_key": "VAE_MODEL",
        "filename": "ae.safetensors",
        "url": "https://huggingface.co/Comfy-Org/Z-Image-Turbo/resolve/main/split_files/vae/ae.safetensors?download=true",
        "label": "Z-Image / FLUX VAE (ae.safetensors)",
    },
]


class SetupWizard:
    def __init__(self, root: tk.Tk, on_complete=None):
        self.root = root
        self.on_complete = on_complete
        self.root.title("LocalPicGenAI Installer & Setup Wizard")
        self.root.geometry("740x670")
        self.root.minsize(640, 560)

        initial_dir = DEFAULT_PATHS["data_dir"]
        os.makedirs(initial_dir, exist_ok=True)
        initial_paths = build_paths_for_dir(initial_dir)
        self.env = load_env_file(initial_paths["env_path"])
        self.is_running = False
        self.current_step = 0
        self.details_visible = False

        detected_backend, detected_msg = detect_gpu_backend()
        saved_backend = self.env.get("GPU_BACKEND", "").strip().lower()
        initial_backend = (
            saved_backend if saved_backend in ("cuda", "vulkan", "cpu") else detected_backend
        )

        self.install_dir_var = tk.StringVar(value=initial_dir)
        self.sync_app_var = tk.BooleanVar(value=True)
        self.repo_url_var = tk.StringVar(value=DEFAULT_REPO_URL)
        self.setup_venv_var = tk.BooleanVar(value=True)
        self.create_launcher_var = tk.BooleanVar(value=True)

        self.mode_var = tk.StringVar(
            value=self.env.get("BACKEND_MODE", "local").strip().lower()
            if self.env.get("BACKEND_MODE", "").strip().lower() in ("public", "local")
            else "local"
        )
        self.api_url_var = tk.StringVar(
            value=self.env.get("PUBLIC_API_BASE_URL", "https://api.openai.com/v1")
        )
        self.api_key_var = tk.StringVar(value=self.env.get("PUBLIC_API_KEY", ""))
        self.api_model_var = tk.StringVar(
            value=self.env.get("PUBLIC_IMAGE_MODEL", "gpt-image-1")
        )

        self.backend_var = tk.StringVar(value=initial_backend)
        self.detection_info_var = tk.StringVar(value=f"Auto-detect: {detected_msg}")
        self.models_dir_var = tk.StringVar(
            value=os.path.expanduser(
                os.path.dirname(self.env.get("DIFFUSION_MODEL", ""))
                or initial_paths["models_dir"]
            )
        )
        self.sd_cli_var = tk.StringVar(
            value=os.path.expanduser(
                self.env.get("SD_CLI_PATH", initial_paths["sd_cli_path"])
            )
        )
        self.build_sd_var = tk.BooleanVar(value=True)
        self.output_dir_var = tk.StringVar(
            value=os.path.expanduser(
                self.env.get("OUTPUT_DIR", initial_paths["output_dir"])
            )
        )
        self.progress_var = tk.StringVar(value="Idle")
        self.file_progress_var = tk.StringVar(value="Current file: Idle (0%)")

        self._build_ui()
        apply_theme(
            self.root,
            theme_name=self.env.get("THEME", "slate_light"),
            extra_labels=[self.step_lbl, self.intro_note_lbl, self.file_progress_lbl],
        )
        self._show_step(0)

    def _build_ui(self):
        container = ttk.Frame(self.root, padding=16)
        container.pack(fill=tk.BOTH, expand=True)

        header = ttk.Frame(container)
        header.pack(fill=tk.X, pady=(0, 10))
        ttk.Label(
            header,
            text="LocalPicGenAI Installer & Setup Wizard",
            font=("TkDefaultFont", 14, "bold"),
        ).pack(side=tk.LEFT)
        self.step_lbl = ttk.Label(header, text="Step 1 of 3")
        self.step_lbl.pack(side=tk.RIGHT)

        footer = ttk.Frame(container)
        footer.pack(fill=tk.X, pady=(10, 0))

        self.back_btn = ttk.Button(footer, text="Back", command=self._go_back)
        self.back_btn.pack(side=tk.LEFT)

        self.next_btn = ttk.Button(
            footer,
            text="Run Setup",
            style="Accent.TButton",
            command=self._go_next,
        )
        self.next_btn.pack(side=tk.RIGHT)

        self.pages = [
            self._build_intro_page(container),
            self._build_config_page(container),
            self._build_run_page(container),
        ]

    def _build_intro_page(self, parent) -> ttk.Frame:
        page = ttk.Frame(parent)

        self.intro_note_lbl = ttk.Label(
            page,
            text=(
                "Lightweight Linux tarball installer: installs/updates app files and virtual "
                "environment into your install directory, writes .env, and sets up Public AI "
                "or Local AI (compiling sd-cli for your hardware and downloading models separately)."
            ),
            wraplength=690,
            justify=tk.LEFT,
        )
        self.intro_note_lbl.pack(anchor=tk.W, pady=(4, 12))

        cards_wrapper = ttk.Frame(page)
        cards_wrapper.pack(fill=tk.BOTH, expand=True, pady=(48, 36))

        cards_row = ttk.Frame(cards_wrapper)
        cards_row.pack(fill=tk.X, anchor=tk.CENTER)
        cards_row.columnconfigure(0, weight=1, uniform="mode")
        cards_row.columnconfigure(1, weight=1, uniform="mode")

        public_card = ttk.LabelFrame(cards_row, text="", padding=16)
        public_card.grid(row=0, column=0, sticky=tk.NSEW, padx=(0, 10))

        ttk.Label(
            public_card,
            text="Option 1: Public AI",
            font=("TkDefaultFont", 12, "bold"),
        ).pack(anchor=tk.W, pady=(0, 8))

        ttk.Label(
            public_card,
            text=(
                "Quick cloud setup using your API endpoint and API key (e.g. OpenAI).\n\n"
                "• Installs app files & .venv\n"
                "• No local model downloads\n"
                "• No GPU compilation required"
            ),
            justify=tk.LEFT,
            wraplength=270,
        ).pack(anchor=tk.NW, pady=(0, 16))

        ttk.Button(
            public_card,
            text="Choose Public AI",
            style="Accent.TButton",
            command=lambda: self._select_mode("public"),
        ).pack(fill=tk.X)

        local_card = ttk.LabelFrame(cards_row, text="", padding=16)
        local_card.grid(row=0, column=1, sticky=tk.NSEW, padx=(10, 0))

        ttk.Label(
            local_card,
            text="Option 2: Local AI",
            font=("TkDefaultFont", 12, "bold"),
        ).pack(anchor=tk.W, pady=(0, 8))

        ttk.Label(
            local_card,
            text=(
                "Private local setup using Z-Image Turbo + Qwen3-4B + VAE.\n\n"
                "• Auto-detects CUDA -> Vulkan -> CPU\n"
                "• Compiles sd-cli for your hardware\n"
                "• Downloads models into ./models"
            ),
            justify=tk.LEFT,
            wraplength=270,
        ).pack(anchor=tk.NW, pady=(0, 16))

        ttk.Button(
            local_card,
            text="Choose Local AI",
            style="Accent.TButton",
            command=lambda: self._select_mode("local"),
        ).pack(fill=tk.X)

        return page

    def _select_mode(self, mode: str):
        self.mode_var.set(mode)
        if mode == "local":
            self._redetect_gpu()
        self._show_step(1)

    def _build_config_page(self, parent) -> ttk.Frame:
        page = ttk.Frame(parent)

        inst_frame = ttk.LabelFrame(
            page, text="Installation & Environment", padding=12
        )
        inst_frame.pack(fill=tk.X, pady=(0, 10))
        inst_frame.columnconfigure(1, weight=1)

        ttk.Label(inst_frame, text="Install Folder:").grid(
            row=0, column=0, sticky=tk.W, pady=(0, 6), padx=(0, 8)
        )
        ttk.Entry(inst_frame, textvariable=self.install_dir_var).grid(
            row=0, column=1, sticky=tk.EW, pady=(0, 6)
        )
        ttk.Button(
            inst_frame,
            text="Browse",
            command=self._on_pick_install_dir,
        ).grid(row=0, column=2, sticky=tk.W, pady=(0, 6), padx=(6, 0))

        ttk.Checkbutton(
            inst_frame,
            text="Install / update app files (from local bundle or git repo)",
            variable=self.sync_app_var,
        ).grid(row=1, column=0, columnspan=3, sticky=tk.W)

        ttk.Label(inst_frame, text="Git Repo URL:").grid(
            row=2, column=0, sticky=tk.W, pady=(4, 4), padx=(0, 8)
        )
        ttk.Entry(inst_frame, textvariable=self.repo_url_var).grid(
            row=2, column=1, columnspan=2, sticky=tk.EW, pady=(4, 4)
        )

        opts_row = ttk.Frame(inst_frame)
        opts_row.grid(row=3, column=0, columnspan=3, sticky=tk.W, pady=(2, 0))
        ttk.Checkbutton(
            opts_row,
            text="Create/update .venv & install Pillow",
            variable=self.setup_venv_var,
        ).pack(side=tk.LEFT, padx=(0, 16))
        ttk.Checkbutton(
            opts_row,
            text="Create launcher script in ~/.local/bin",
            variable=self.create_launcher_var,
        ).pack(side=tk.LEFT)

        self.public_frame = ttk.LabelFrame(
            page, text="Public AI Configuration", padding=12
        )
        self.public_frame.columnconfigure(1, weight=1)

        ttk.Label(self.public_frame, text="API Base URL:").grid(
            row=0, column=0, sticky=tk.W, pady=(0, 6), padx=(0, 8)
        )
        ttk.Entry(self.public_frame, textvariable=self.api_url_var).grid(
            row=0, column=1, sticky=tk.EW, pady=(0, 6)
        )

        ttk.Label(self.public_frame, text="API Key:").grid(
            row=1, column=0, sticky=tk.W, pady=(0, 6), padx=(0, 8)
        )
        ttk.Entry(self.public_frame, textvariable=self.api_key_var, show="*").grid(
            row=1, column=1, sticky=tk.EW, pady=(0, 6)
        )

        ttk.Label(self.public_frame, text="Image Model:").grid(
            row=2, column=0, sticky=tk.W, padx=(0, 8)
        )
        ttk.Entry(self.public_frame, textvariable=self.api_model_var).grid(
            row=2, column=1, sticky=tk.EW
        )

        self.local_frame = ttk.LabelFrame(
            page, text="Local AI — GPU & Model Paths", padding=12
        )
        self.local_frame.columnconfigure(1, weight=1)

        ttk.Label(
            self.local_frame,
            textvariable=self.detection_info_var,
            wraplength=620,
        ).grid(row=0, column=0, columnspan=3, sticky=tk.W, pady=(0, 6))

        gpu_row = ttk.Frame(self.local_frame)
        gpu_row.grid(row=1, column=0, columnspan=3, sticky=tk.W, pady=(0, 8))
        ttk.Label(gpu_row, text="Backend:").pack(side=tk.LEFT, padx=(0, 8))
        for val, text in [("cuda", "CUDA"), ("vulkan", "Vulkan"), ("cpu", "CPU")]:
            ttk.Radiobutton(
                gpu_row, text=text, value=val, variable=self.backend_var
            ).pack(side=tk.LEFT, padx=(0, 12))
        ttk.Button(
            gpu_row, text="Re-detect", command=self._redetect_gpu
        ).pack(side=tk.LEFT, padx=(6, 0))

        ttk.Label(self.local_frame, text="Models Folder:").grid(
            row=2, column=0, sticky=tk.W, pady=(0, 6), padx=(0, 8)
        )
        ttk.Entry(self.local_frame, textvariable=self.models_dir_var).grid(
            row=2, column=1, sticky=tk.EW, pady=(0, 6)
        )
        ttk.Button(
            self.local_frame,
            text="Browse",
            command=lambda: self._pick_dir(self.models_dir_var),
        ).grid(row=2, column=2, sticky=tk.W, pady=(0, 6), padx=(6, 0))

        ttk.Label(self.local_frame, text="sd-cli Binary:").grid(
            row=3, column=0, sticky=tk.W, pady=(0, 6), padx=(0, 8)
        )
        ttk.Entry(self.local_frame, textvariable=self.sd_cli_var).grid(
            row=3, column=1, sticky=tk.EW, pady=(0, 6)
        )
        ttk.Button(
            self.local_frame,
            text="Browse",
            command=lambda: self._pick_file(self.sd_cli_var),
        ).grid(row=3, column=2, sticky=tk.W, pady=(0, 6), padx=(6, 0))

        ttk.Checkbutton(
            self.local_frame,
            text="Compile stable-diffusion.cpp (sd-cli) automatically if missing",
            variable=self.build_sd_var,
        ).grid(row=4, column=0, columnspan=3, sticky=tk.W)

        out_frame = ttk.LabelFrame(page, text="Output Folder", padding=12)
        out_frame.pack(fill=tk.X, pady=(10, 0))
        out_frame.columnconfigure(1, weight=1)

        ttk.Label(out_frame, text="Save Images To:").grid(
            row=0, column=0, sticky=tk.W, padx=(0, 8)
        )
        ttk.Entry(out_frame, textvariable=self.output_dir_var).grid(
            row=0, column=1, sticky=tk.EW
        )
        ttk.Button(
            out_frame,
            text="Browse",
            command=lambda: self._pick_dir(self.output_dir_var),
        ).grid(row=0, column=2, sticky=tk.W, padx=(6, 0))

        return page

    def _build_run_page(self, parent) -> ttk.Frame:
        page = ttk.Frame(parent)

        box = ttk.LabelFrame(page, text="Installer Progress", padding=12)
        box.pack(fill=tk.BOTH, expand=True)

        ttk.Label(box, text="Overall Setup:").pack(anchor=tk.W, pady=(0, 2))
        self.progress_bar = ttk.Progressbar(
            box, mode="determinate", maximum=100, value=0
        )
        self.progress_bar.pack(fill=tk.X, pady=(0, 4))
        ttk.Label(box, textvariable=self.progress_var).pack(anchor=tk.W, pady=(0, 10))

        ttk.Label(box, text="Current File Download:").pack(anchor=tk.W, pady=(0, 2))
        self.file_progress_bar = ttk.Progressbar(
            box, mode="determinate", maximum=100, value=0
        )
        self.file_progress_bar.pack(fill=tk.X, pady=(0, 4))
        self.file_progress_lbl = ttk.Label(box, textvariable=self.file_progress_var)
        self.file_progress_lbl.pack(anchor=tk.W, pady=(0, 8))

        toggle_row = ttk.Frame(box)
        toggle_row.pack(fill=tk.X, pady=(2, 0))
        self.toggle_details_btn = ttk.Button(
            toggle_row,
            text="Show Details",
            command=self._toggle_details,
        )
        self.toggle_details_btn.pack(side=tk.LEFT)

        # Hidden by default for a clean UI
        self.details_frame = ttk.Frame(box)
        self.log_text = tk.Text(
            self.details_frame,
            height=12,
            wrap=tk.WORD,
            state=tk.DISABLED,
            font=("TkFixedFont", 9),
        )
        self.log_text.tag_configure("error", foreground="#d93025")
        scrollbar = ttk.Scrollbar(
            self.details_frame, orient=tk.VERTICAL, command=self.log_text.yview
        )
        self.log_text.configure(yscrollcommand=scrollbar.set)
        self.log_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        return page

    def _set_details_visible(self, visible: bool):
        self.details_visible = visible
        if self.details_visible:
            self.details_frame.pack(fill=tk.BOTH, expand=True, pady=(8, 0))
            self.toggle_details_btn.configure(text="Hide Details")
        else:
            self.details_frame.pack_forget()
            self.toggle_details_btn.configure(text="Show Details")

    def _toggle_details(self):
        self._set_details_visible(not self.details_visible)

    def _on_pick_install_dir(self):
        chosen = filedialog.askdirectory(
            initialdir=self.install_dir_var.get() or DEFAULT_PATHS["data_dir"]
        )
        if chosen:
            old_paths = build_paths_for_dir(self.install_dir_var.get().strip())
            new_paths = build_paths_for_dir(chosen)
            self.install_dir_var.set(chosen)
            if self.models_dir_var.get().strip() in ("", old_paths["models_dir"]):
                self.models_dir_var.set(new_paths["models_dir"])
            if self.output_dir_var.get().strip() in ("", old_paths["output_dir"]):
                self.output_dir_var.set(new_paths["output_dir"])
            if self.sd_cli_var.get().strip() in ("", old_paths["sd_cli_path"]):
                self.sd_cli_var.set(new_paths["sd_cli_path"])

    def _pick_dir(self, var: tk.StringVar):
        chosen = filedialog.askdirectory(
            initialdir=var.get() or self.install_dir_var.get() or DEFAULT_PATHS["data_dir"]
        )
        if chosen:
            var.set(chosen)

    def _pick_file(self, var: tk.StringVar):
        chosen = filedialog.askopenfilename(
            initialdir=os.path.dirname(
                var.get() or self.install_dir_var.get() or DEFAULT_PATHS["data_dir"]
            )
        )
        if chosen:
            var.set(chosen)

    def _redetect_gpu(self):
        backend, msg = detect_gpu_backend()
        self.backend_var.set(backend)
        self.detection_info_var.set(f"Auto-detect: {msg}")

    def _append_log(self, msg: str, is_error: bool = False):
        self.log_text.configure(state=tk.NORMAL)
        if is_error:
            self.log_text.insert(tk.END, msg + "\n", ("error",))
        else:
            self.log_text.insert(tk.END, msg + "\n")
        self.log_text.see(tk.END)
        self.log_text.configure(state=tk.DISABLED)

    def _report_error(self, context: str, exc: BaseException):
        tb_str = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
        full_msg = f"[{context}] {type(exc).__name__}: {exc}\n{tb_str}"
        self.root.after(0, self._set_details_visible, True)
        self.root.after(0, self._append_log, full_msg, True)

    def _run_logged_cmd(self, cmd: list[str], cwd: str | None = None):
        self.root.after(0, self._append_log, f"$ {' '.join(cmd)}", False)
        proc = subprocess.Popen(
            cmd,
            cwd=cwd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            clean = line.rstrip("\r\n")
            if clean:
                self.root.after(0, self._append_log, clean, False)
        return_code = proc.wait()
        if return_code != 0:
            raise subprocess.CalledProcessError(return_code, cmd)

    def _set_file_progress(self, pct: float, status_text: str, indeterminate: bool = False):
        if indeterminate:
            self.file_progress_bar.configure(mode="indeterminate")
            self.file_progress_bar.start(12)
        else:
            self.file_progress_bar.stop()
            self.file_progress_bar.configure(mode="determinate", maximum=100)
            self.file_progress_bar["value"] = max(0.0, min(100.0, pct))
        self.file_progress_var.set(status_text)

    def _show_step(self, idx: int):
        self.current_step = idx
        for i, p in enumerate(self.pages):
            if i == idx:
                p.pack(fill=tk.BOTH, expand=True)
            else:
                p.pack_forget()

        self.step_lbl.configure(text=f"Step {idx + 1} of 3")
        self.back_btn.configure(
            state=tk.NORMAL if idx > 0 and not self.is_running else tk.DISABLED
        )

        if idx == 0:
            self.next_btn.configure(text="Next", state=tk.DISABLED)
        elif idx == 1:
            if self.mode_var.get() == "public":
                self.public_frame.pack(fill=tk.X)
                self.local_frame.pack_forget()
            else:
                self.local_frame.pack(fill=tk.X)
                self.public_frame.pack_forget()
            self.next_btn.configure(text="Run Setup", state=tk.NORMAL)
        elif idx == 2:
            self.next_btn.configure(text="Finish", state=tk.DISABLED)

    def _go_back(self):
        if self.is_running or self.current_step == 0:
            return
        self._show_step(self.current_step - 1)

    def _go_next(self):
        if self.is_running:
            return
        if self.current_step == 1:
            if self.mode_var.get() == "public" and not self.api_key_var.get().strip():
                messagebox.showwarning(
                    "Missing API Key",
                    "Please enter an API key for Public AI.",
                )
                return
            self._show_step(2)
            self._start_setup_worker()
        elif self.current_step == 2:
            if self.on_complete:
                self.on_complete()
            else:
                self.root.destroy()

    def _start_setup_worker(self):
        self.is_running = True
        self.back_btn.configure(state=tk.DISABLED)
        self.next_btn.configure(state=tk.DISABLED)
        self.progress_bar["value"] = 0
        self.progress_var.set("Starting installation...")
        self.file_progress_bar.stop()
        self.file_progress_bar.configure(mode="determinate", maximum=100, value=0)
        self.file_progress_var.set("Current file: Idle (0%)")
        self.log_text.configure(state=tk.NORMAL)
        self.log_text.delete("1.0", tk.END)
        self.log_text.configure(state=tk.DISABLED)

        threading.Thread(target=self._run_setup, daemon=True).start()

    def _install_app_files(self, install_dir: str):
        has_local_app = os.path.isfile(os.path.join(BASE_DIR, "LocalPicGenAI.py"))
        if has_local_app:
            if os.path.abspath(BASE_DIR) != os.path.abspath(install_dir):
                self.root.after(
                    0, self._append_log, f"Copying bundled app files to {install_dir}...", False
                )
                for fname in APP_FILES:
                    src = os.path.join(BASE_DIR, fname)
                    if os.path.isfile(src):
                        shutil.copy2(src, os.path.join(install_dir, fname))
                for subdir in ("assets", "src", "modules", "ui"):
                    src_d = os.path.join(BASE_DIR, subdir)
                    if os.path.isdir(src_d):
                        shutil.copytree(
                            src_d, os.path.join(install_dir, subdir), dirs_exist_ok=True
                        )
            else:
                self.root.after(
                    0, self._append_log, f"Running directly from {install_dir}; skipping copy.", False
                )
            return

        repo_url = self.repo_url_var.get().strip() or DEFAULT_REPO_URL
        if not shutil.which("git"):
            raise RuntimeError(
                f"No bundled app files found next to setup_wizard.py and 'git' is not installed "
                f"to clone {repo_url}."
            )

        git_marker = os.path.join(install_dir, ".git")
        if os.path.isdir(git_marker):
            self.root.after(0, self._append_log, f"Updating existing repo in {install_dir}...", False)
            self._run_logged_cmd(["git", "-C", install_dir, "pull", "--ff-only"])
        else:
            existing_non_wizard = [
                p for p in os.listdir(install_dir) if p != os.path.basename(__file__)
            ]
            if existing_non_wizard:
                clone_tmp = os.path.join(install_dir, "_repo_checkout")
                if os.path.isdir(clone_tmp):
                    shutil.rmtree(clone_tmp)
                self.root.after(0, self._append_log, f"Cloning {repo_url} into {clone_tmp}...", False)
                self._run_logged_cmd(["git", "clone", repo_url, clone_tmp])
                for item in os.listdir(clone_tmp):
                    if item == ".git":
                        continue
                    src_item = os.path.join(clone_tmp, item)
                    dst_item = os.path.join(install_dir, item)
                    if os.path.isdir(src_item):
                        shutil.copytree(src_item, dst_item, dirs_exist_ok=True)
                    else:
                        shutil.copy2(src_item, dst_item)
                shutil.rmtree(clone_tmp, ignore_errors=True)
            else:
                self.root.after(0, self._append_log, f"Cloning {repo_url} into {install_dir}...", False)
                self._run_logged_cmd(["git", "clone", repo_url, install_dir])

    def _setup_venv_and_deps(self, install_dir: str) -> str:
        venv_dir = os.path.join(install_dir, ".venv")
        venv_python = os.path.join(venv_dir, "bin", "python")

        if not os.path.isfile(venv_python):
            self.root.after(0, self._append_log, f"Creating virtual environment at {venv_dir}...", False)
            self._run_logged_cmd([sys.executable, "-m", "venv", venv_dir])

        self.root.after(0, self._append_log, "Installing/verifying Pillow in .venv...", False)
        self._run_logged_cmd(
            [venv_python, "-m", "pip", "install", "--upgrade", "pip", "pillow"]
        )
        return venv_python

    def _write_launcher_script(self, install_dir: str, venv_python: str):
        bin_dir = os.path.expanduser("~/.local/bin")
        os.makedirs(bin_dir, exist_ok=True)
        launcher_path = os.path.join(bin_dir, "localpicgenai")
        app_entry = os.path.join(install_dir, "LocalPicGenAI.py")
        py_exec = venv_python if os.path.isfile(venv_python) else sys.executable

        script_content = (
            "#!/usr/bin/env bash\n"
            "set -e\n"
            f'export LOCALPICGENAI_DATA_DIR="{install_dir}"\n'
            f'cd "{install_dir}"\n'
            f'exec "{py_exec}" "{app_entry}" "$@"\n'
        )
        with open(launcher_path, "w", encoding="utf-8") as f:
            f.write(script_content)
        os.chmod(launcher_path, 0o755)
        self.root.after(0, self._append_log, f"Created launcher script at {launcher_path}", False)

    def _run_setup(self):
        orig_stdout, orig_stderr = sys.stdout, sys.stderr
        sys.stdout = _LogStreamWriter(self._append_log, self.root, orig_stdout, is_error=False)
        sys.stderr = _LogStreamWriter(self._append_log, self.root, None, is_error=True)

        mode = self.mode_var.get()
        install_dir = os.path.expanduser(
            self.install_dir_var.get().strip() or DEFAULT_PATHS["data_dir"]
        )
        paths = build_paths_for_dir(install_dir)
        env_path = paths["env_path"]

        output_dir = os.path.expanduser(
            self.output_dir_var.get().strip() or paths["output_dir"]
        )

        updates: dict[str, str] = {
            "BACKEND_MODE": mode,
            "OUTPUT_DIR": output_dir,
        }

        try:
            os.makedirs(install_dir, exist_ok=True)
            os.makedirs(output_dir, exist_ok=True)

            if self.sync_app_var.get():
                self.root.after(0, self.progress_var.set, "Installing/updating app files...")
                self._install_app_files(install_dir)

            venv_python = os.path.join(install_dir, ".venv", "bin", "python")
            if self.setup_venv_var.get():
                self.root.after(0, self.progress_var.set, "Setting up Python .venv...")
                venv_python = self._setup_venv_and_deps(install_dir)

            if self.create_launcher_var.get():
                self._write_launcher_script(install_dir, venv_python)

            self.root.after(0, self.progress_bar.configure, {"value": 15})

            if mode == "public":
                self.root.after(0, self._append_log, "Configuring Public AI...", False)
                self.root.after(0, self.progress_bar.configure, {"value": 60})
                updates["PUBLIC_API_BASE_URL"] = (
                    self.api_url_var.get().strip() or "https://api.openai.com/v1"
                )
                updates["PUBLIC_API_KEY"] = self.api_key_var.get().strip()
                updates["PUBLIC_IMAGE_MODEL"] = (
                    self.api_model_var.get().strip() or "gpt-image-1"
                )
                save_env_file(env_path, updates)
                self.root.after(0, self._append_log, f"Saved settings to {env_path}", False)
                self.root.after(0, self.progress_bar.configure, {"value": 100})
                self.root.after(
                    0,
                    self._set_file_progress,
                    100.0,
                    "Current file: Not required (Public AI)",
                    False,
                )
                self.root.after(0, self._finish_setup, True, "Public AI setup complete.")
                return

            backend = self.backend_var.get()
            models_dir = os.path.expanduser(
                self.models_dir_var.get().strip() or paths["models_dir"]
            )
            sd_cli_path = os.path.expanduser(
                self.sd_cli_var.get().strip() or paths["sd_cli_path"]
            )
            os.makedirs(models_dir, exist_ok=True)

            updates["GPU_BACKEND"] = backend
            updates["SD_CLI_PATH"] = sd_cli_path

            self.root.after(0, self._append_log, f"Selected GPU backend: {backend.upper()}", False)

            if not os.path.isfile(sd_cli_path):
                if self.build_sd_var.get():
                    self.root.after(
                        0, self.progress_var.set, "Compiling sd-cli for hardware..."
                    )
                    self._build_sd_cli(paths["sd_cpp_dir"], sd_cli_path, backend)
                else:
                    self.root.after(
                        0,
                        self._append_log,
                        f"Warning: {sd_cli_path} not found and auto-build is off.",
                        False,
                    )
            else:
                self.root.after(0, self._append_log, f"Found sd-cli at {sd_cli_path}", False)

            self.root.after(0, self.progress_bar.configure, {"value": 30})

            total_models = len(MODEL_DOWNLOADS)
            for idx, item in enumerate(MODEL_DOWNLOADS):
                dest_path = os.path.join(models_dir, item["filename"])
                updates[item["env_key"]] = dest_path
                base_pct = 30.0 + (idx / total_models) * 65.0
                span_pct = 65.0 / total_models

                if os.path.exists(dest_path) and os.path.getsize(dest_path) > 0:
                    self.root.after(
                        0,
                        self._append_log,
                        f"Already exists, skipping: {item['filename']}",
                        False,
                    )
                    self.root.after(
                        0,
                        self._set_file_progress,
                        100.0,
                        f"{item['filename']}: 100% (already present)",
                        False,
                    )
                else:
                    self.root.after(
                        0,
                        self.progress_var.set,
                        f"Downloading model {idx + 1} of {total_models}: {item['filename']}",
                    )
                    self.root.after(
                        0,
                        self._append_log,
                        f"Downloading {item['label']} -> {dest_path}",
                        False,
                    )
                    self._download_file_with_retry(
                        url=item["url"],
                        dest_path=dest_path,
                        filename=item["filename"],
                        base_overall_pct=base_pct,
                        span_overall_pct=span_pct,
                    )
                    self.root.after(
                        0, self._append_log, f"Downloaded {item['filename']}", False
                    )

                self.root.after(
                    0, self.progress_bar.configure, {"value": base_pct + span_pct}
                )

            save_env_file(env_path, updates)
            self.root.after(0, self._append_log, f"Saved configuration to {env_path}", False)
            self.root.after(0, self.progress_bar.configure, {"value": 100})
            self.root.after(0, self._finish_setup, True, "Local AI setup complete.")

        except Exception as exc:
            err_summary = f"Setup error: {type(exc).__name__}: {exc}"
            self._report_error("_run_setup", exc)
            self.root.after(0, self._finish_setup, False, err_summary)
        finally:
            try:
                sys.stdout.flush()
                sys.stderr.flush()
            except Exception:
                pass
            sys.stdout = orig_stdout
            sys.stderr = orig_stderr

    def _build_sd_cli(self, repo_dir: str, target_cli: str, backend: str):
        if not shutil.which("cmake"):
            raise RuntimeError("cmake is not installed; cannot build sd-cli automatically.")

        if not os.path.exists(os.path.join(repo_dir, "CMakeLists.txt")):
            if not shutil.which("git"):
                raise RuntimeError("git is not installed; cannot clone stable-diffusion.cpp.")
            self.root.after(0, self._append_log, "Cloning stable-diffusion.cpp...", False)
            self._run_logged_cmd(
                [
                    "git",
                    "clone",
                    "--recursive",
                    "https://github.com/leejet/stable-diffusion.cpp.git",
                    repo_dir,
                ]
            )

        build_dir = os.path.join(repo_dir, "build")
        cmake_cmd = ["cmake", "-S", repo_dir, "-B", build_dir, "-DCMAKE_BUILD_TYPE=Release"]
        if backend == "vulkan":
            cmake_cmd.append("-DSD_VULKAN=ON")
        elif backend == "cuda":
            cmake_cmd.append("-DSD_CUBLAS=ON")

        self.root.after(0, self._append_log, f"Configuring CMake ({backend})...", False)
        self._run_logged_cmd(cmake_cmd)

        jobs = str(os.cpu_count() or 4)
        self.root.after(0, self._append_log, f"Building sd-cli using {jobs} jobs...", False)
        self._run_logged_cmd(
            ["cmake", "--build", build_dir, "--config", "Release", "-j", jobs]
        )

        built_bin = os.path.join(build_dir, "bin", "sd-cli")
        if not os.path.exists(built_bin):
            raise RuntimeError("Build finished but sd-cli binary was not found.")
        if os.path.abspath(built_bin) != os.path.abspath(target_cli):
            os.makedirs(os.path.dirname(target_cli), exist_ok=True)
            shutil.copy2(built_bin, target_cli)

    def _download_file_with_retry(
        self,
        url: str,
        dest_path: str,
        filename: str,
        base_overall_pct: float,
        span_overall_pct: float,
        max_retries: int = 3,
    ):
        tmp_path = dest_path + ".part"
        chunk_size = 1024 * 256
        last_ui_update = 0.0
        last_err: Exception | None = None

        for attempt in range(1, max_retries + 1):
            existing_bytes = os.path.getsize(tmp_path) if os.path.exists(tmp_path) else 0
            headers = {"User-Agent": "LocalPicGenAI-Wizard/1.0"}
            if existing_bytes > 0:
                headers["Range"] = f"bytes={existing_bytes}-"

            try:
                req = urllib.request.Request(url, headers=headers)
                with urllib.request.urlopen(req, timeout=60) as resp:
                    status = getattr(resp, "status", 200)
                    content_len_header = resp.headers.get("Content-Length")
                    rem_bytes = (
                        int(content_len_header)
                        if content_len_header and content_len_header.isdigit()
                        else None
                    )

                    if existing_bytes > 0 and status != 206:
                        existing_bytes = 0
                        mode = "wb"
                    else:
                        mode = "ab" if existing_bytes > 0 else "wb"

                    total_bytes = (
                        existing_bytes + rem_bytes if rem_bytes is not None else None
                    )
                    downloaded = existing_bytes

                    with open(tmp_path, mode) as out:
                        while True:
                            chunk = resp.read(chunk_size)
                            if not chunk:
                                break
                            out.write(chunk)
                            downloaded += len(chunk)

                            now = time.monotonic()
                            if now - last_ui_update >= 0.15:
                                last_ui_update = now
                                self._emit_download_progress(
                                    filename=filename,
                                    downloaded=downloaded,
                                    total_bytes=total_bytes,
                                    base_overall_pct=base_overall_pct,
                                    span_overall_pct=span_overall_pct,
                                )

                    if total_bytes is not None and downloaded < total_bytes:
                        raise IOError(
                            f"Incomplete download ({downloaded}/{total_bytes} bytes)."
                        )

                    self._emit_download_progress(
                        filename=filename,
                        downloaded=downloaded,
                        total_bytes=total_bytes or downloaded,
                        base_overall_pct=base_overall_pct,
                        span_overall_pct=span_overall_pct,
                    )
                    os.replace(tmp_path, dest_path)
                    return

            except (urllib.error.URLError, TimeoutError, OSError, IOError) as exc:
                last_err = exc
                if attempt < max_retries:
                    backoff = attempt * 2
                    self._report_error(
                        f"download attempt {attempt}/{max_retries} for {filename}", exc
                    )
                    self.root.after(
                        0,
                        self._set_file_progress,
                        0.0,
                        f"{filename}: Retrying in {backoff}s (attempt {attempt + 1}/{max_retries})...",
                        False,
                    )
                    time.sleep(backoff)

        raise RuntimeError(
            f"Failed to download {filename} after {max_retries} attempts: {last_err}"
        )

    def _emit_download_progress(
        self,
        filename: str,
        downloaded: int,
        total_bytes: int | None,
        base_overall_pct: float,
        span_overall_pct: float,
    ):
        dl_mb = downloaded / (1024 * 1024)
        if total_bytes and total_bytes > 0:
            tot_mb = total_bytes / (1024 * 1024)
            pct = max(0.0, min(100.0, (downloaded / total_bytes) * 100.0))
            overall_pct = base_overall_pct + (pct / 100.0) * span_overall_pct
            status = f"{filename}: {pct:.1f}% ({dl_mb:.1f} / {tot_mb:.1f} MB)"
            self.root.after(0, self._set_file_progress, pct, status, False)
            self.root.after(0, self.progress_bar.configure, {"value": overall_pct})
        else:
            status = f"{filename}: {dl_mb:.1f} MB downloaded"
            self.root.after(0, self._set_file_progress, 0.0, status, True)

    def _finish_setup(self, success: bool, message: str):
        self.is_running = False
        self.progress_var.set(message)
        self.back_btn.configure(state=tk.NORMAL if self.current_step > 0 else tk.DISABLED)
        self.next_btn.configure(state=tk.NORMAL if success else tk.DISABLED)
        if not success:
            messagebox.showerror(
                "Setup Failed",
                f"{message}\n\nCheck the details log below for the full error.",
            )


if __name__ == "__main__":
    root = tk.Tk(className="LocalPicGenAI Setup Wizard")
    SetupWizard(root)
    root.mainloop()