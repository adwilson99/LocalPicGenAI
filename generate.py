import subprocess
import os

# --- UPDATE THESE PATHS ---
SD_CLI_PATH = os.path.expanduser("~/Documents/Programming/localIMGgen/stable-diffusion.cpp/build/bin/sd-cli")
DIFFUSION_MODEL = os.path.expanduser("/home/adwilson/.lmstudio/models/abenzerps/Qwen-Image-2.1-Turbo-Quantized/qwen-image-2.1-turbo-Q4_K_M.gguf")
LLM_ENCODER = os.path.expanduser("/home/adwilson/.lmstudio/models/Qwen/Qwen3-VL-8B-Instruct-Q3_K_M.gguf")
VAE_MODEL = os.path.expanduser("/home/adwilson/.lmstudio/models/Qwen/qwen_image_2.1_vae_bf16.safetensors")
# --------------------------

# --- SPEED & MEMORY TUNING (16GB Shared RAM + Radeon iGPU) ---
WIDTH = 768            # Try 512 or 768 for faster iteration; 1024 is much slower
HEIGHT = 768
STEPS = 8              # Turbo models are distilled for ~8 steps
CFG_SCALE = 1.0        # 1.0 avoids running an extra unconditioned pass per step
SAMPLING_METHOD = "euler"
FLOW_SHIFT = 3
# -------------------------------------------------------------

def generate_image():
    prompt = input("Enter your image prompt: ").strip()
    if not prompt:
        print("Prompt cannot be empty.")
        return

    output_file = "output.png"
    print(f"\nGenerating image on Radeon Vulkan GPU... ({WIDTH}x{HEIGHT}, {STEPS} steps, CFG {CFG_SCALE})")

    cmd = [
        SD_CLI_PATH,
        "--diffusion-model", DIFFUSION_MODEL,
        "--llm", LLM_ENCODER,
        "--vae", VAE_MODEL,
        "-p", prompt,
        "-o", output_file,
        "-W", str(WIDTH),
        "-H", str(HEIGHT),
        "--steps", str(STEPS),
        "--cfg-scale", str(CFG_SCALE),
        "--sampling-method", SAMPLING_METHOD,
        "--flow-shift", str(FLOW_SHIFT),
        "--flash-attn", "off,diffusion=on",
        "--offload-to-cpu",
        # "--vae-tiling",  # Uncomment if supported by your sd-cli build to lower decode memory
    ]

    try:
        subprocess.run(cmd, check=True)
        print(f"\nSuccess! Saved to {os.path.abspath(output_file)}")
    except subprocess.CalledProcessError as e:
        print(f"\nGeneration failed with exit code {e.returncode}")

if __name__ == "__main__":
    generate_image()