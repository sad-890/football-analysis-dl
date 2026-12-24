"""
Member 1 — Dataset Preparation
Runs Metrica Sports tracking/events cleaning and football image organization.
"""

import subprocess
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent


def main():
    for script in ["prepare_metrica.py", "prepare_images.py"]:
        print(f"[Dataset Prep] Running {script}...")
        subprocess.run([sys.executable, str(SRC_DIR / script)], check=True)
    print("[Dataset Prep] All datasets prepared.")


if __name__ == "__main__":
    main()
