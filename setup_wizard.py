import ctypes
import glob
import os
import shutil
import subprocess
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import urllib.error
import urllib.request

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

    os.makedirs(os.path.dirname(os.path.abspath(env_path)), exist_ok=True)
    with open(env_path, "w", encoding="utf-8") as f:
        f.writelines(lines)


def detect_gpu_backend() -> tuple[str, str]:
    """Detect best available Linux backend in priority order: cuda -> vulkan -> cpu."""
    # 1. CUDA check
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

    # 2. Vulkan check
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

    # 3. CPU fallback
    return (
        "cpu",
        "No CUDA or Vulkan device detected; falling back to CPU execution.",
    )


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ENV_PATH = os.path.join(BASE_DIR, ".env")
DEFAULT_MODELS_DIR = os.path.join(BASE_DIR, "models")
DEFAULT_OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
DEFAULT_SD_CPP_DIR = os.path.join(BASE_DIR, "stable-diffusion.cpp")
DEFAULT_SD_CLI_PATH = os.path.join(DEFAULT_SD_CPP_DIR, "build", "bin", "sd-cli")

# Fixed, known-good Z-Image Turbo stack (V1 locks model choices for reliability)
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
        self.root.title("Setup Wizard — LocalPicGenAI")
        self.root.geometry("720x630")
        self.root.minsize(620, 540)

        self.env = load_env_file(ENV_PATH)
        self.is_running = False
        self.current_step = 0

        detected_backend, detected_msg = detect_gpu_backend()
        saved_backend = self.env.get("GPU_BACKEND", "").strip().lower()
        initial_backend = (
            saved_backend if saved_backend in ("cuda", "vulkan", "cpu") else detected_backend
        )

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
                or DEFAULT_MODELS_DIR
            )
        )
        self.sd_cli_var = tk.StringVar(
            value=os.path.expanduser(
                self.env.get("SD_CLI_PATH", DEFAULT_SD_CLI_PATH)
            )
        )
        self.build_sd_var = tk.BooleanVar(value=True)
        self.output_dir_var = tk.StringVar(
            value=os.path.expanduser(self.env.get("OUTPUT_DIR", DEFAULT_OUTPUT_DIR))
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
            text="Setup Wizard",
            font=("TkDefaultFont", 14, "bold"),
        ).pack(side=tk.LEFT)
        self.step_lbl = ttk.Label(header, text="Step 1 of 3")
        self.step_lbl.pack(side=tk.RIGHT)

        footer = ttk.Frame(container)
        footer.pack(fill=tk.X, pady=(0, 14))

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
                "Choose how you want to set up image generation. Both options write your "
                "settings to .env; V1 keeps the local model stack fixed to a verified working setup."
            ),
            wraplength=670,
            justify=tk.LEFT,
        )
        self.intro_note_lbl.pack(anchor=tk.W, pady=(4, 12))

        cards_wrapper = ttk.Frame(page)
        cards_wrapper.pack(fill=tk.BOTH, expand=True, pady=(64, 48))

        cards_row = ttk.Frame(cards_wrapper)
        cards_row.pack(fill=tk.X, anchor=tk.CENTER)
        cards_row.columnconfigure(0, weight=1, uniform="mode")
        cards_row.columnconfigure(1, weight=1, uniform="mode")

        # Box 1: Public AI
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
                "• Fast setup in under a minute\n"
                "• No local model downloads\n"
                "• No GPU compilation required"
            ),
            justify=tk.LEFT,
            wraplength=260,
        ).pack(anchor=tk.NW, pady=(0, 16))

        ttk.Button(
            public_card,
            text="Choose Public AI",
            style="Accent.TButton",
            command=lambda: self._select_mode("public"),
        ).pack(fill=tk.X)

        # Box 2: Local AI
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
                "• Downloads locked models to ./models\n"
                "• Checks or compiles sd-cli on Linux"
            ),
            justify=tk.LEFT,
            wraplength=260,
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

        # Public AI frame
        self.public_frame = ttk.LabelFrame(
            page, text="Public AI Configuration", padding=12
        )
        self.public_frame.columnconfigure(1, weight=1)

        ttk.Label(self.public_frame, text="API Base URL:").grid(
            row=0, column=0, sticky=tk.W, pady=(0, 8), padx=(0, 8)
        )
        ttk.Entry(self.public_frame, textvariable=self.api_url_var).grid(
            row=0, column=1, sticky=tk.EW, pady=(0, 8)
        )

        ttk.Label(self.public_frame, text="API Key:").grid(
            row=1, column=0, sticky=tk.W, pady=(0, 8), padx=(0, 8)
        )
        ttk.Entry(self.public_frame, textvariable=self.api_key_var, show="*").grid(
            row=1, column=1, sticky=tk.EW, pady=(0, 8)
        )

        ttk.Label(self.public_frame, text="Image Model:").grid(
            row=2, column=0, sticky=tk.W, padx=(0, 8)
        )
        ttk.Entry(self.public_frame, textvariable=self.api_model_var).grid(
            row=2, column=1, sticky=tk.EW
        )

        # Local AI frame
        self.local_frame = ttk.LabelFrame(
            page, text="Local AI — GPU & Model Paths", padding=12
        )
        self.local_frame.columnconfigure(1, weight=1)

        ttk.Label(
            self.local_frame,
            textvariable=self.detection_info_var,
            wraplength=600,
        ).grid(row=0, column=0, columnspan=3, sticky=tk.W, pady=(0, 8))

        gpu_row = ttk.Frame(self.local_frame)
        gpu_row.grid(row=1, column=0, columnspan=3, sticky=tk.W, pady=(0, 10))
        ttk.Label(gpu_row, text="Backend:").pack(side=tk.LEFT, padx=(0, 8))
        for val, text in [("cuda", "CUDA"), ("vulkan", "Vulkan"), ("cpu", "CPU")]:
            ttk.Radiobutton(
                gpu_row, text=text, value=val, variable=self.backend_var
            ).pack(side=tk.LEFT, padx=(0, 12))
        ttk.Button(
            gpu_row, text="Re-detect", command=self._redetect_gpu
        ).pack(side=tk.LEFT, padx=(6, 0))

        ttk.Label(self.local_frame, text="Models Folder:").grid(
            row=2, column=0, sticky=tk.W, pady=(0, 8), padx=(0, 8)
        )
        ttk.Entry(self.local_frame, textvariable=self.models_dir_var).grid(
            row=2, column=1, sticky=tk.EW, pady=(0, 8)
        )
        ttk.Button(
            self.local_frame,
            text="Browse",
            command=lambda: self._pick_dir(self.models_dir_var),
        ).grid(row=2, column=2, sticky=tk.W, pady=(0, 8), padx=(6, 0))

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
            text="Build stable-diffusion.cpp (sd-cli) automatically if missing",
            variable=self.build_sd_var,
        ).grid(row=4, column=0, columnspan=3, sticky=tk.W)

        # Shared output directory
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

        box = ttk.LabelFrame(page, text="Setup Progress & Log", padding=12)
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
        self.file_progress_lbl.pack(anchor=tk.W, pady=(0, 10))

        self.log_text = tk.Text(
            box, height=13, wrap=tk.WORD, state=tk.DISABLED, font=("TkFixedFont", 9)
        )
        self.log_text.pack(fill=tk.BOTH, expand=True)

        return page

    def _pick_dir(self, var: tk.StringVar):
        chosen = filedialog.askdirectory(initialdir=var.get() or BASE_DIR)
        if chosen:
            var.set(chosen)

    def _pick_file(self, var: tk.StringVar):
        chosen = filedialog.askopenfilename(initialdir=os.path.dirname(var.get() or BASE_DIR))
        if chosen:
            var.set(chosen)

    def _redetect_gpu(self):
        backend, msg = detect_gpu_backend()
        self.backend_var.set(backend)
        self.detection_info_var.set(f"Auto-detect: {msg}")

    def _append_log(self, msg: str):
        self.log_text.configure(state=tk.NORMAL)
        self.log_text.insert(tk.END, msg + "\n")
        self.log_text.see(tk.END)
        self.log_text.configure(state=tk.DISABLED)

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
        self.progress_var.set("Starting setup...")
        self.file_progress_bar.stop()
        self.file_progress_bar.configure(mode="determinate", maximum=100, value=0)
        self.file_progress_var.set("Current file: Idle (0%)")
        self.log_text.configure(state=tk.NORMAL)
        self.log_text.delete("1.0", tk.END)
        self.log_text.configure(state=tk.DISABLED)

        threading.Thread(target=self._run_setup, daemon=True).start()

    def _run_setup(self):
        mode = self.mode_var.get()
        output_dir = os.path.expanduser(self.output_dir_var.get().strip() or DEFAULT_OUTPUT_DIR)
        os.makedirs(output_dir, exist_ok=True)

        updates: dict[str, str] = {
            "BACKEND_MODE": mode,
            "OUTPUT_DIR": output_dir,
        }

        try:
            if mode == "public":
                self.root.after(0, self._append_log, "Configuring Public AI...")
                self.root.after(0, self.progress_bar.configure, {"value": 50})
                updates["PUBLIC_API_BASE_URL"] = self.api_url_var.get().strip() or "https://api.openai.com/v1"
                updates["PUBLIC_API_KEY"] = self.api_key_var.get().strip()
                updates["PUBLIC_IMAGE_MODEL"] = self.api_model_var.get().strip() or "gpt-image-1"
                save_env_file(ENV_PATH, updates)
                self.root.after(0, self._append_log, f"Saved settings to {ENV_PATH}")
                self.root.after(0, self.progress_bar.configure, {"value": 100})
                self.root.after(
                    0, self._set_file_progress, 100.0, "Current file: Not required (Public AI)", False
                )
                self.root.after(0, self._finish_setup, True, "Public AI setup complete.")
                return

            # Local AI mode
            backend = self.backend_var.get()
            models_dir = os.path.expanduser(
                self.models_dir_var.get().strip() or DEFAULT_MODELS_DIR
            )
            sd_cli_path = os.path.expanduser(
                self.sd_cli_var.get().strip() or DEFAULT_SD_CLI_PATH
            )
            os.makedirs(models_dir, exist_ok=True)

            updates["GPU_BACKEND"] = backend
            updates["SD_CLI_PATH"] = sd_cli_path

            self.root.after(0, self._append_log, f"Selected GPU backend: {backend.upper()}")

            # 1. Build sd-cli if missing and requested
            if not os.path.isfile(sd_cli_path):
                if self.build_sd_var.get():
                    self.root.after(
                        0, self.progress_var.set, "Checking/building sd-cli..."
                    )
                    self._build_sd_cli(DEFAULT_SD_CPP_DIR, sd_cli_path, backend)
                else:
                    self.root.after(
                        0,
                        self._append_log,
                        f"Warning: {sd_cli_path} not found and auto-build is off.",
                    )
            else:
                self.root.after(0, self._append_log, f"Found sd-cli at {sd_cli_path}")

            self.root.after(0, self.progress_bar.configure, {"value": 25})

            # 2. Download locked Z-Image Turbo models
            total_models = len(MODEL_DOWNLOADS)
            for idx, item in enumerate(MODEL_DOWNLOADS):
                dest_path = os.path.join(models_dir, item["filename"])
                updates[item["env_key"]] = dest_path
                base_pct = 25.0 + (idx / total_models) * 65.0
                span_pct = 65.0 / total_models

                if os.path.exists(dest_path) and os.path.getsize(dest_path) > 0:
                    self.root.after(
                        0,
                        self._append_log,
                        f"Already exists, skipping: {item['filename']}",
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
                    )
                    self._download_file_with_retry(
                        url=item["url"],
                        dest_path=dest_path,
                        filename=item["filename"],
                        base_overall_pct=base_pct,
                        span_overall_pct=span_pct,
                    )
                    self.root.after(
                        0, self._append_log, f"Downloaded {item['filename']}"
                    )

                self.root.after(
                    0, self.progress_bar.configure, {"value": base_pct + span_pct}
                )

            save_env_file(ENV_PATH, updates)
            self.root.after(0, self._append_log, f"Saved configuration to {ENV_PATH}")
            self.root.after(0, self.progress_bar.configure, {"value": 100})
            self.root.after(0, self._finish_setup, True, "Local AI setup complete.")

        except Exception as exc:
            self.root.after(0, self._append_log, f"ERROR: {exc}")
            self.root.after(0, self._finish_setup, False, f"Setup error: {exc}")

    def _build_sd_cli(self, repo_dir: str, target_cli: str, backend: str):
        if not shutil.which("cmake"):
            raise RuntimeError("cmake is not installed; cannot build sd-cli automatically.")

        if not os.path.exists(os.path.join(repo_dir, "CMakeLists.txt")):
            if not shutil.which("git"):
                raise RuntimeError("git is not installed; cannot clone stable-diffusion.cpp.")
            self.root.after(0, self._append_log, "Cloning stable-diffusion.cpp...")
            subprocess.run(
                [
                    "git",
                    "clone",
                    "--recursive",
                    "https://github.com/leejet/stable-diffusion.cpp.git",
                    repo_dir,
                ],
                check=True,
            )

        build_dir = os.path.join(repo_dir, "build")
        cmake_cmd = ["cmake", "-B", build_dir, "-DCMAKE_BUILD_TYPE=Release"]
        if backend == "vulkan":
            cmake_cmd.append("-DSD_VULKAN=ON")
        elif backend == "cuda":
            cmake_cmd.append("-DSD_CUBLAS=ON")

        self.root.after(0, self._append_log, f"Configuring CMake ({backend})...")
        subprocess.run(cmake_cmd, check=True)

        jobs = str(os.cpu_count() or 4)
        self.root.after(0, self._append_log, f"Building sd-cli using {jobs} jobs...")
        subprocess.run(
            ["cmake", "--build", build_dir, "--config", "Release", "-j", jobs],
            check=True,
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
        chunk_size = 1024 * 256  # 256 KB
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

                    # If server ignored Range and returned 200 instead of 206, restart from 0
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

                    # Verify complete size when Content-Length is known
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
                    self.root.after(
                        0,
                        self._append_log,
                        f"Download interrupted for {filename} (attempt {attempt}/{max_retries}): "
                        f"{exc}. Retrying in {backoff}s...",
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
            file_pct = min(100.0, (downloaded / total_bytes) * 100.0)
            status_str = f"{filename}: {file_pct:.1f}% ({dl_mb:.1f} / {tot_mb:.1f} MB)"
            overall_pct = base_overall_pct + (file_pct / 100.0) * span_overall_pct
            self.root.after(0, self._set_file_progress, file_pct, status_str, False)
            self.root.after(0, self.progress_bar.configure, {"value": overall_pct})
        else:
            status_str = f"{filename}: {dl_mb:.1f} MB downloaded"
            self.root.after(0, self._set_file_progress, 0.0, status_str, True)

    def _finish_setup(self, ok: bool, summary: str):
        self.is_running = False
        self.progress_var.set(summary)
        self.back_btn.configure(state=tk.NORMAL if not ok else tk.DISABLED)
        self.next_btn.configure(state=tk.NORMAL)
        if not ok:
            messagebox.showerror("Setup Failed", summary)


if __name__ == "__main__":
    root = tk.Tk()
    app = SetupWizard(root)
    root.mainloop()