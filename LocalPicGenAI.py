import os
from pathlib import Path
import subprocess
import sys
import tkinter as tk

from gui_generate import ZImageGUI, load_config


def get_writable_data_dir() -> str:
    """Resolve a writable directory for user state, models, outputs, and builds."""
    for env_key in ("LOCALPICGENAI_DATA_DIR", "XDG_DATA_HOME"):
        raw = os.environ.get(env_key, "").strip()
        if raw:
            p = Path(os.path.expanduser(raw))
            return str(p if p.name == "LocalPicGenAI" else p / "LocalPicGenAI")

    if os.environ.get("FLATPAK_ID"):
        return os.path.expanduser(
            "~/.var/app/io.github.adwilson99.LocalPicGenAI/data/LocalPicGenAI"
        )

    cwd = os.getcwd()
    if cwd and os.access(cwd, os.W_OK):
        return cwd

    return os.path.dirname(os.path.abspath(__file__))


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = get_writable_data_dir()
ENV_PATH = os.path.join(DATA_DIR, ".env")
SETUP_WIZARD_PATH = os.path.join(BASE_DIR, "setup_wizard.py")


def run_setup_wizard_subprocess() -> int:
    """Run setup_wizard.py in its own process so Tk state is clean before launching the GUI."""
    os.makedirs(DATA_DIR, exist_ok=True)
    proc = subprocess.run([sys.executable, SETUP_WIZARD_PATH], cwd=DATA_DIR)
    return proc.returncode


def launch_main_gui():
    """Reload .env configuration and start ZImageGUI."""
    load_config()
    # root = tk.Tk()
    root = tk.Tk(className="LocalPicGenAI")
    app = ZImageGUI(root)
    root.mainloop()


def main():
    if not os.path.exists(ENV_PATH):
        exit_code = run_setup_wizard_subprocess()
        if not os.path.exists(ENV_PATH):
            print(
                f"Setup did not complete: '{ENV_PATH}' was not created "
                f"(wizard exit code: {exit_code}). The setup wizard may have been "
                "cancelled or encountered an error before saving configuration.",
                file=sys.stderr,
            )
            print(
                f"Run '{sys.executable} {SETUP_WIZARD_PATH}' directly to inspect any errors or try again.",
                file=sys.stderr,
            )
            return

    launch_main_gui()


if __name__ == "__main__":
    main()