"""
Dataset Preparation Script - Metrica Sports Tracking & Events
Cleans raw Metrica CSV files (multi-row headers, missing values) into
ready-to-use CSVs for:
  - Track 7: RNN / LSTM / GRU (player trajectory sequences)
  - Track 8: Match Statistics & Analysis (distance, heatmaps, events)
"""

import csv
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = BASE_DIR / "sample-data" / "data"
OUT_DIR = BASE_DIR / "processed_data" / "metrica"


def clean_tracking_csv(raw_path: Path, out_path: Path, team_prefix: str) -> dict:
    """Fix Metrica's 3-row header into a single clean header row."""
    with raw_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        row0 = next(reader)  # Team names
        row1 = next(reader)  # Jersey numbers
        row2 = next(reader)  # Period, Frame, Time [s], PlayerXX, ..., Ball

        # Build clean column names
        headers = ["Period", "Frame", "Time_s"]
        col_idx = 3
        while col_idx < len(row2):
            name = row2[col_idx].strip()
            if name:
                clean_name = name.replace(" ", "")
                if clean_name.lower() == "ball":
                    headers.append("Ball_X")
                    headers.append("Ball_Y")
                else:
                    headers.append(f"{team_prefix}_{clean_name}_X")
                    headers.append(f"{team_prefix}_{clean_name}_Y")
                col_idx += 2
            else:
                col_idx += 1

        out_path.parent.mkdir(parents=True, exist_ok=True)
        row_count = 0
        with out_path.open("w", encoding="utf-8", newline="") as out_f:
            writer = csv.writer(out_f)
            writer.writerow(headers)
            for row in reader:
                if len(row) >= len(headers):
                    writer.writerow(row[: len(headers)])
                    row_count += 1

    return {"file": out_path.name, "rows": row_count, "columns": len(headers)}


def clean_events_csv(raw_path: Path, out_path: Path) -> dict:
    """Clean Metrica raw events CSV with standardized column names."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    event_counts = {}
    row_count = 0

    with raw_path.open("r", encoding="utf-8", newline="") as f, out_path.open(
        "w", encoding="utf-8", newline=""
    ) as out_f:
        reader = csv.DictReader(f)
        fieldnames = [
            "Team",
            "Type",
            "Subtype",
            "Period",
            "Start_Frame",
            "Start_Time_s",
            "End_Frame",
            "End_Time_s",
            "From_Player",
            "To_Player",
            "Start_X",
            "Start_Y",
            "End_X",
            "End_Y",
        ]
        writer = csv.DictWriter(out_f, fieldnames=fieldnames)
        writer.writeheader()

        for r in reader:
            ev_type = (r.get("Type") or "").strip()
            event_counts[ev_type] = event_counts.get(ev_type, 0) + 1
            writer.writerow(
                {
                    "Team": (r.get("Team") or "").strip(),
                    "Type": ev_type,
                    "Subtype": (r.get("Subtype") or "").strip(),
                    "Period": (r.get("Period") or "").strip(),
                    "Start_Frame": (r.get("Start Frame") or "").strip(),
                    "Start_Time_s": (r.get("Start Time [s]") or "").strip(),
                    "End_Frame": (r.get("End Frame") or "").strip(),
                    "End_Time_s": (r.get("End Time [s]") or "").strip(),
                    "From_Player": (r.get("From") or "").strip(),
                    "To_Player": (r.get("To") or "").strip(),
                    "Start_X": (r.get("Start X") or "").strip(),
                    "Start_Y": (r.get("Start Y") or "").strip(),
                    "End_X": (r.get("End X") or "").strip(),
                    "End_Y": (r.get("End Y") or "").strip(),
                }
            )
            row_count += 1

    return {"file": out_path.name, "rows": row_count, "event_types": event_counts}


def export_lstm_sample_trajectories(
    clean_tracking_path: Path, out_path: Path, max_frames: int = 25000
) -> dict:
    """
    Create a compact, NaN-free long-format CSV (Frame, Time_s, Player, X, Y)
    so the RNN/LSTM/GRU teammate can build sequences directly.
    """
    rows_written = 0
    with clean_tracking_path.open("r", encoding="utf-8", newline="") as f, out_path.open(
        "w", encoding="utf-8", newline=""
    ) as out_f:
        reader = csv.DictReader(f)
        x_cols = [c for c in reader.fieldnames if c.endswith("_X") and not c.startswith("Ball")]
        writer = csv.writer(out_f)
        writer.writerow(["Frame", "Time_s", "Player", "X", "Y"])

        for i, row in enumerate(reader):
            if i >= max_frames:
                break
            frame = row["Frame"]
            time_s = row["Time_s"]
            for xc in x_cols:
                yc = xc[:-2] + "_Y"
                xv, yv = row[xc], row[yc]
                if xv and yv and xv != "NaN" and yv != "NaN":
                    player_name = xc[:-2]
                    writer.writerow([frame, time_s, player_name, xv, yv])
                    rows_written += 1

    return {"file": out_path.name, "rows": rows_written}


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Preparing Metrica datasets into: {OUT_DIR}\n")

    for game_num in [1, 2]:
        game_dir = RAW_DATA_DIR / f"Sample_Game_{game_num}"
        home_raw = game_dir / f"Sample_Game_{game_num}_RawTrackingData_Home_Team.csv"
        away_raw = game_dir / f"Sample_Game_{game_num}_RawTrackingData_Away_Team.csv"
        events_raw = game_dir / f"Sample_Game_{game_num}_RawEventsData.csv"

        home_out = OUT_DIR / f"game{game_num}_tracking_home_clean.csv"
        away_out = OUT_DIR / f"game{game_num}_tracking_away_clean.csv"
        events_out = OUT_DIR / f"game{game_num}_events_clean.csv"

        h_info = clean_tracking_csv(home_raw, home_out, "Home")
        a_info = clean_tracking_csv(away_raw, away_out, "Away")
        e_info = clean_events_csv(events_raw, events_out)

        print(f"Game {game_num}:")
        print(f"  - {h_info['file']}: {h_info['rows']:,} frames, {h_info['columns']} cols")
        print(f"  - {a_info['file']}: {a_info['rows']:,} frames, {a_info['columns']} cols")
        print(f"  - {e_info['file']}: {e_info['rows']:,} events | top types: {dict(list(e_info['event_types'].items())[:5])}")

    lstm_out = OUT_DIR / "lstm_ready_trajectories_game1.csv"
    lstm_info = export_lstm_sample_trajectories(
        OUT_DIR / "game1_tracking_home_clean.csv", lstm_out, max_frames=25000
    )
    print(f"\nLSTM-ready trajectories: {lstm_info['file']} ({lstm_info['rows']:,} clean (X,Y) rows)")
    print("\nDone!")


if __name__ == "__main__":
    main()
