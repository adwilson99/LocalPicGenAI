# <img src="assets/icons/LocalPicGenAI.png" alt="LocalPicGenAI icon" width="36" align="absmiddle"> LocalPicGenAI

A lightweight, native Linux desktop GUI for AI image generation built with Python and Tkinter, supporting both **Public AI** (OpenAI-compatible image APIs) and **Local AI** (private on-device execution powered by `stable-diffusion.cpp` and GGUF models).

## Project Background

**LocalPicGenAI** is aimed at making local AI image generation practical on everyday consumer hardware while keeping generation times reasonable—ideally around **30 seconds**—without sacrificing decent visual quality. The default open-source models were deliberately chosen for this balance of speed, footprint, and output quality:

- **Diffusion Model:** `z-image-turbo-Q4_K_M.gguf`
- **LLM Encoder:** `Qwen3-4B-Q4_K_M.gguf`
- **VAE Model:** `ae.safetensors`

As model architectures, quantization, and inference engines advance, the goal is to keep improving generation speed and image quality while lowering hardware requirements over time—potentially even small enough to run locally on a mobile phone one day.

> **Early Development Notice:** This project is still under heavy active development, though it is designed to work across most Linux distributions.

### Hardware Recommendations

- **Recommended Baseline:** At least **16 GB RAM** paired with either an **NVIDIA** GPU (preferred) or an **AMD** GPU (via **Vulkan**).
- **CPU Fallback:** CPU execution works out of the box, though you should not expect sub-30-second generation times on CPU alone.

## Features

- **Dual Backend Modes:** Switch between **Public AI** (cloud API endpoint + key) and **Local AI** (local `sd-cli` execution with no external cloud dependency).
- **Hardware Auto-Detection:** Automatically checks for **CUDA** (`nvidia-smi`), then **Vulkan** (`libvulkan` / ICDs / `vulkaninfo`), and falls back to **CPU** when no GPU backend is available.
- **Interactive Installer & Setup Wizard:** Installs app files and a local `.venv`, creates a `localpicgenai` launcher in `~/.local/bin`, compiles `sd-cli` for your hardware, and downloads the required model files with progress, retry/resume support, and a toggleable details log.
- **Presets & `.env` Configuration:** Configurable Normal, Preview, and Icon presets (dimensions, steps, and filename prefixes), output folder path, and theme settings stored in `.env`.
- **Live Stage Progress & Quick Actions:** Tracks conditioning, denoising steps, and VAE decoding in real time, with one-click **View Image** and **Open Folder** via `xdg-open`.

## Quick Start

### Recommended: Tarball Installer (`localpicgenai-linux-installer.tar.gz`)

1. Download **`localpicgenai-linux-installer.tar.gz`** from this repository (or its GitHub Releases page).
2. Extract and run the Setup Wizard:

   ```bash
   mkdir -p /tmp/lpg-test
   tar -xzvf localpicgenai-linux-installer.tar.gz -C /tmp/lpg-test
   python3 /tmp/lpg-test/setup_wizard.py
   ```

3. After setup finishes, launch the app (ensure `~/.local/bin` is in your `PATH`):

   ```bash
   localpicgenai
   ```

For full details, system prerequisites, and manual/developer setup, see **[INSTALL.md](INSTALL.md)**.

### Manual / Developer Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python3 LocalPicGenAI.py
```

If `.env` does not exist yet in the data directory, `LocalPicGenAI.py` launches `setup_wizard.py` first and opens the main GUI once setup completes.

## Configuration (`.env`)

Copy `.env.example` to `.env` or let the Setup Wizard generate it for you:

```text
BACKEND_MODE: local or public
GPU_BACKEND: cuda, vulkan, or cpu (used when BACKEND_MODE=local)
SD_CLI_PATH: Path to the sd-cli binary
DIFFUSION_MODEL, LLM_ENCODER, VAE_MODEL: Paths to the local model files
OUTPUT_DIR: Directory where generated PNG images are saved
THEME: UI theme name (e.g., slate_light)
NORMAL_SIZE, NORMAL_STEPS, NORMAL_PREFIX: Normal mode preset settings
PREVIEW_SIZE, PREVIEW_STEPS, PREVIEW_PREFIX: Preview mode preset settings
PUBLIC_API_BASE_URL, PUBLIC_API_KEY, PUBLIC_IMAGE_MODEL: Settings for BACKEND_MODE=public
```

## FAQ

This code is intended to be helpful with minimal fuss.

- **Was this vibe coded?**
  Yes, it was vibe coded. If you want to write it from scratch, please be my guest!
- **Does this use Chinese AI models?**
  Yes, it uses Chinese open-weight AI models, and I don't have a problem with that. Once downloaded, they run 100% locally on your own hardware—if you don't believe me, unplug your Ethernet or turn off Wi-Fi and you can still generate images.
- **Are there content filters or safety guardrails on the local models?**
  No. There are no safeguards built into these local models—if you ask for inappropriate images, you will get inappropriate images. **YOU HAVE BEEN WARNED!**