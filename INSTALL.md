# Installing LocalPicGenAI on Linux

This guide covers installing **LocalPicGenAI** using the lightweight `localpicgenai-linux-installer.tar.gz` archive, as well as running from source.

## 1. Prerequisites

### All Setups
- **Python 3** (`python3`) with Tkinter (`python3-tk` on Debian/Ubuntu) and `venv` support
- **`~/.local/bin` on your `PATH`** so you can run `localpicgenai` from any terminal:

  ```bash
  echo 'export PATH="$HOME/.local/bin:$PATH"' >> ~/.bashrc
  source ~/.bashrc
  ```

### Additional Tools for Local AI (`sd-cli` Compilation)
If you choose **Option 2: Local AI** and let the wizard compile `stable-diffusion.cpp` (`sd-cli`) automatically:
- `git` and `cmake` (plus a C/C++ compiler such as `g++` / `build-essential`)
- **Vulkan:** Vulkan runtime/loader and ICD driver (`vulkaninfo` / Mesa / RADV or vendor Vulkan driver)
- **CUDA:** NVIDIA driver and CUDA toolkit (`nvidia-smi` / `nvcc`)

*(If you choose **Option 1: Public AI**, you do not need `cmake`, `git`, GPU toolkits, or large local model downloads.)*

## 2. Install via `localpicgenai-linux-installer.tar.gz`

1. Download **`localpicgenai-linux-installer.tar.gz`** from the [GitHub Releases](https://github.com/adwilson99/LocalPicGenAI/releases) page.
2. Extract the archive and run the Setup Wizard:

   ```bash
   tar -xzvf localpicgenai-linux-installer.tar.gz
   cd localpicgenai
   python3 setup_wizard.py
   ```

3. In the wizard:
   - Choose **Option 1: Public AI** (enter API base URL, API key, and model) or **Option 2: Local AI** (confirm detected GPU backend, paths, and auto-build of `sd-cli`).
   - Click **Run Setup**. You can click **Show Details** at any time during setup to view live `git`, `pip`, `cmake`, and error logs.
   - Click **Finish** once setup completes.

By default, the installer places application files, `.venv`, `stable-diffusion.cpp`, `models/`, `outputs/`, and `.env` under `~/.local/share/LocalPicGenAI`, and creates a launcher at `~/.local/bin/localpicgenai`.

## 3. Launch the Application

Once installed, start `LocalPicGenAI` from your terminal:

```bash
localpicgenai
```

If `~/.local/bin` is not on your `PATH`, run the launcher directly:

```bash
~/.local/bin/localpicgenai
```

You can clean up the extracted `localpicgenai/` installer folder and `.tar.gz` archive after installation if you no longer need them:

```bash
rm -rf localpicgenai localpicgenai-linux-installer.tar.gz
```

## 4. Updating or Re-running Setup

- To reconfigure settings, recompile `sd-cli`, or verify/download missing models, run `python3 ~/.local/share/LocalPicGenAI/setup_wizard.py` (or extract a newer `localpicgenai-linux-installer.tar.gz`, `cd localpicgenai`, and run `python3 setup_wizard.py`).
- If an error occurs during setup, a **Setup Failed** dialog appears and the details log opens automatically with error output highlighted in red.