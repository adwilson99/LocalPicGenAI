import os
import subprocess
import sys
import tkinter as tk

from gui_generate import ZImageGUI, load_config

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ENV_PATH = os.path.join(BASE_DIR, ".env")
SETUP_WIZARD_PATH = os.path.join(BASE_DIR, "setup_wizard.py")


def run_setup_wizard_subprocess() -> int:
    """Run setup_wizard.py in its own process so Tk state is clean before launching the GUI."""
    proc = subprocess.run([sys.executable, SETUP_WIZARD_PATH], cwd=BASE_DIR)
    return proc.returncode


def launch_main_gui():
    """Reload .env configuration and start ZImageGUI."""
    load_config()
    #root = tk.Tk()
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
                "Run 'python setup_wizard.py' directly to inspect any errors or try again.",
                file=sys.stderr,
            )
            return

    launch_main_gui()


if __name__ == "__main__":
    main()