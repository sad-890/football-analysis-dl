"""
Final Football Analysis System — Unified Runner
Runs the modular team pipeline end-to-end (Members 5, 6, 7, 8) and builds final_system_report.json.
"""

import json
import subprocess
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = BASE_DIR / "src"
OUT_DIR = BASE_DIR / "outputs"


def run_step(script_name: str):
    print(f"\n{'=' * 60}\nRunning {script_name} ...\n{'=' * 60}")
    subprocess.run([sys.executable, str(SRC_DIR / script_name)], check=True)


def main():
    for step in [
        "05_model_training.py",
        "06_evaluation_prediction.py",
        "07_rnn_lstm_gru.py",
        "08_match_statistics.py",
    ]:
        run_step(step)

    print("\nPipeline complete! See outputs/ for all plots, CSVs, and final_system_report.json.")


if __name__ == "__main__":
    main()
