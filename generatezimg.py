import subprocess
import os
import argparse

# --- MODEL PATHS ---
SD_CLI_PATH = os.path.expanduser("~/Documents/Programming/localIMGgen/stable-diffusion.cpp/build/bin/sd-cli")
DIFFUSION_MODEL = os.path.expanduser("/home/adwilson/.lmstudio/models/z-image-turbo-Q4_K_M.gguf")
LLM_ENCODER = os.path.expanduser("/home/adwilson/.lmstudio/models/Qwen3-4B-Q4_K_M.gguf")
VAE_MODEL = os.path.expanduser("/home/adwilson/.lmstudio/models/ae.safetensors")
# -------------------

# --- NORMAL MODE SETTINGS (Your current baseline) ---
NORMAL_WIDTH = 512
NORMAL_HEIGHT = 512
NORMAL_STEPS = 5
NORMAL_OUTPUT = "output_zimage.png"

# --- PREVIEW MODE SETTINGS (Ultra-fast, low-quality draft <= ~30s) ---
PREVIEW_WIDTH = 384
PREVIEW_HEIGHT = 384
PREVIEW_STEPS = 3
PREVIEW_OUTPUT = "preview_zimage.png"

# --- SHARED TURBO SETTINGS ---
CFG_SCALE = 1.0
SAMPLING_METHOD = "euler"
FLOW_SHIFT = 3
USE_OFFLOAD_TO_CPU = True
THREADS = os.cpu_count() or 4
# -----------------------------


def generate_image(preview: bool = False):
    prompt = input("Enter your image prompt: ").strip()
    if not prompt:
        print("Prompt cannot be empty.")
        return

    if preview:
        width = PREVIEW_WIDTH
        height = PREVIEW_HEIGHT
        steps = PREVIEW_STEPS
        output_file = PREVIEW_OUTPUT
        mode_label = "PREVIEW"
    else:
        width = NORMAL_WIDTH
        height = NORMAL_HEIGHT
        steps = NORMAL_STEPS
        output_file = NORMAL_OUTPUT
        mode_label = "NORMAL"

    print(
        f"\nGenerating Z-Image Turbo [{mode_label}] on Radeon Vulkan GPU... "
        f"({width}x{height}, {steps} steps, CFG {CFG_SCALE})"
    )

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
        "--flash-attn",
        "off,diffusion=on",
        "--vae-tiling",
    ]

    if USE_OFFLOAD_TO_CPU:
        cmd.append("--offload-to-cpu")

    try:
        subprocess.run(cmd, check=True)
        print(f"\nSuccess! Saved to {os.path.abspath(output_file)}")
    except subprocess.CalledProcessError as e:
        print(f"\nGeneration failed with exit code {e.returncode}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate images locally using Z-Image Turbo via sd-cli."
    )
    parser.add_argument(
        "--preview",
        action="store_true",
        help="Generate a fast, low-quality preview image (~30s or less).",
    )
    args = parser.parse_args()
    generate_image(preview=args.preview)