# <img src="assets/icons/LocalPicGenAI.png" alt="LocalPicGenAI icon" width="36" align="absmiddle"> LocalPicGenAI

A lightweight, native Linux desktop GUI for AI image generation built with Python and Tkinter, supporting both **Public AI** (OpenAI-compatible image APIs) and **Local AI** (private on-device execution powered by `stable-diffusion.cpp` and GGUF models).

## Features

- **Dual Backend Modes:** Switch between **Public AI** (cloud API endpoint + key) and **Local AI** (local `sd-cli` execution with no external cloud dependency).
- **Hardware Auto-Detection:** Automatically checks for **CUDA** (`nvidia-smi`), then **Vulkan** (`libvulkan` / ICDs / `vulkaninfo`), and falls back to **CPU** when no GPU backend is available.
- **Interactive Setup Wizard:** Guides first-time setup or reconfiguration, detects hardware, optionally builds `sd-cli`, and downloads the required model files with per-file progress and retry/resume support.
- **Presets & `.env` Configuration:** Configurable Normal, Preview, and Icon presets (dimensions, steps, and filename prefixes), output folder path, and theme settings stored in `.env`.
- **Live Stage Progress & Quick Actions:** Tracks conditioning, denoising steps, and VAE decoding in real time, with one-click **View Image** and **Open Folder** via `xdg-open`.

## Quick Start

1. **Create and activate a virtual environment, then install Python dependencies:**

   ```bash
   python3 -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   python LocalPicGenAI.py```

   If .env does not exist yet, LocalPicGenAI.py starts setup_wizard.py first and opens the main GUI once setup finishes.

If .env already exists, it launches gui_generate.py directly.

## Configuration (.env)
Copy .env.example to .env or let the Setup Wizard generate it for you:

```BACKEND_MODE: local or public

GPU_BACKEND: cuda, vulkan, or cpu (used when BACKEND_MODE=local)

SD_CLI_PATH: Path to the sd-cli binary

DIFFUSION_MODEL, LLM_ENCODER, VAE_MODEL: Paths to the local model files

OUTPUT_DIR: Directory where generated PNG images are saved

THEME: UI theme name (e.g., slate_light)

NORMAL_SIZE, NORMAL_STEPS, NORMAL_PREFIX: Normal mode preset settings

PREVIEW_SIZE, PREVIEW_STEPS, PREVIEW_PREFIX: Preview mode preset settings

PUBLIC_API_BASE_URL, PUBLIC_API_KEY, PUBLIC_IMAGE_MODEL: Settings for BACKEND_MODE=public```

