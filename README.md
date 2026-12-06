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
- **Edit Image (`Image-to-Image`):** Load an image from disk (*Browse Image...*) or reuse the previous result (*Use Last Output*), enter editing instructions, and compare results against the original (*Show Original* / *Show Edited*).
- **Streamlined Edit UI:** Switching to the **Edit Image** tab hides generate-mode presets to give more vertical space for source previews, instructions, and output viewing.
- **Setup Wizard:** Configure paths, GPU/CPU backend, theme, and optional public API settings via `.env`.

## Image Editing Guide

When using **Edit Image**, small changes in **Edit Strength** and phrasing can dramatically affect how much of the original image is preserved:

1. **Choose a Source Image:** Click **Browse Image...** to pick a local image, or click **Use Last Output** to iterate on your most recent generation. Dimensions automatically snap to multiples of 16 for local diffusion/VAE compatibility.
2. **Write Clear Change + Keep Instructions:** State both what should change and what should stay the same.
   - *Example:* `change hair color to vibrant pink, keep face, outfit, and background unchanged`
   - *Example:* `adjust lighting to warm golden hour sunlight, keep subject and scene details intact`
3. **Pick the Right Edit Strength:**
   - **Subtle (`~0.40`):** Best for minor color shifts, lighting adjustments, or small detail tweaks while keeping most of the original intact.
   - **Balanced (`~0.60`, default):** Good middle ground for targeted edits; explicitly name elements you want preserved so they do not drift.
   - **Creative (`~0.80`+):** Allows major transformations, but can heavily alter faces, clothing, poses, or background objects—even if you ask to keep them. If a subject or person changes too much, lower **Edit Strength** and tighten your prompt.
4. **Compare & Iterate:** After an edit finishes, use **Show Original** / **Show Edited** to inspect changes, or click **Use Last Output** to chain refinements.

## Quick Start

### Recommended: Tarball Installer (`localpicgenai-linux-installer.tar.gz`)

1. Download **`localpicgenai-linux-installer.tar.gz`** from the [GitHub Releases](https://github.com/adwilson99/LocalPicGenAI/releases) page.
2. Extract and run the Setup Wizard:

   ```bash
   tar -xzvf localpicgenai-linux-installer.tar.gz
   cd localpicgenai
   python3 setup_wizard.py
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
- **Do I get Free AI Tokens???**
  Only if you're using the local models, then everything is free, but if you put in **YOUR API KEY** to use the public model, IT WILL CONSUME YOUR TOKENS!!! and remember generating or editing images using AI isn't cheap!!! thats why we gave you the local option.
- **Can I Sell the Images generated** 
  Only if you use the local models that we recommended, those follow MIT or Apache 2.0 licenses which allow you to sell the outputed images.  If editing an image, make sure you own the rights to the image first!
  If you put in your own API key, then your rights depend on whatever public AI you're using and whatever plan you signed up for.