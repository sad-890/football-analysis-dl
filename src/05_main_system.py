"""
Final Football Analysis System
Integrates all three tracks into one unified pipeline and prints a complete summary report:
  1. CNN Scene Classifier (Shot / Pass / Normal)
  2. LSTM Player Trajectory Predictor (Next-frame X, Y)
  3. Match Statistics & Heatmaps (Distance, Heatmaps, Events)
"""

import json
import subprocess
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = BASE_DIR / "src"
OUT_DIR = BASE_DIR / "outputs"


def run_step(script_name: str):
    script_path = SRC_DIR / script_name
    print(f"\n{'=' * 65}")
    print(f"Running {script_name} ...")
    print(f"{'=' * 65}")
    subprocess.run([sys.executable, str(script_path)], check=True)


def main():
    run_step("02_cnn_train_eval.py")
    run_step("03_lstm_tracking.py")
    run_step("04_statistics_heatmaps.py")

    cnn = json.loads((OUT_DIR / "cnn" / "cnn_metrics.json").read_text(encoding="utf-8"))
    lstm = json.loads((OUT_DIR / "lstm" / "lstm_metrics.json").read_text(encoding="utf-8"))
    stats = json.loads((OUT_DIR / "statistics" / "statistics_summary.json").read_text(encoding="utf-8"))

    final_report = {
        "project": "Final Football Analysis System",
        "track_1_cnn_scene_classification": cnn,
        "track_2_lstm_trajectory_prediction": lstm,
        "track_3_match_statistics": stats,
    }
    report_path = OUT_DIR / "final_system_report.json"
    report_path.write_text(json.dumps(final_report, indent=2), encoding="utf-8")

    print("\n" + "=" * 65)
    print("FINAL FOOTBALL ANALYSIS SYSTEM — SUMMARY REPORT")
    print("=" * 65)
    print(f"1. CNN Scene Classifier    : Test Accuracy = {cnn['test_acc']*100:.2f}% ({cnn['classes']})")
    print(f"2. LSTM Trajectory Model   : Mean Position Error = {lstm['mean_error_meters']:.3f} m")
    top_p = stats["top_distance_player"]
    print(f"3. Top Distance Player     : {top_p['Player']} ({top_p['Distance_km']} km in {top_p['Minutes']} min)")
    print(f"4. Match Events (Game 1)   : {stats['total_events']} total ({stats['passes_total']} passes, {stats['shots_total']} shots)")
    print(f"\nFull JSON report saved to: {report_path}")


if __name__ == "__main__":
    main()
