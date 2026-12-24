# Football Deep Learning Project — Prepared Datasets Guide

This folder contains all prepared datasets and preparation scripts for the team.

## Folder Structure

```text
Deep Learning Project/
├── processed_data/
│   ├── images_dataset/                  # Ready for CNN (Tasks 2–6)
│   │   ├── Shot/                        # 271 images
│   │   ├── Pass/                        # 86 images
│   │   ├── Normal/                      # 115 images
│   │   └── labels.csv                   # filename, label
│   └── metrica/                         # Ready for RNN/LSTM & Statistics (Tasks 7–8)
│       ├── game1_tracking_home_clean.csv   (145,006 frames, 33 cols)
│       ├── game1_tracking_away_clean.csv   (145,006 frames, 33 cols)
│       ├── game1_events_clean.csv          (1,745 events)
│       ├── game2_tracking_home_clean.csv   (141,156 frames, 33 cols)
│       ├── game2_tracking_away_clean.csv   (141,156 frames, 29 cols)
│       ├── game2_events_clean.csv          (1,935 events)
│       └── lstm_ready_trajectories_game1.csv (275,000 NaN-free Frame,Time_s,Player,X,Y rows)
├── src/
│   ├── extract_frames.py                # OpenCV video-to-frames extraction script
│   ├── prepare_images.py                # Organizes football images into Shot/Pass/Normal
│   └── prepare_metrica.py               # Cleans Metrica multi-row headers & exports LSTM CSV
├── sample-data/                         # Raw Metrica Sports sample data (3 games)
└── video_data/football_frames_raw/      # Raw downloaded football match images (372 images)
```

## Quick Guide for Each Teammate

- **Image Preprocessing & DataLoader (Tasks 2–3):**
  Load `processed_data/images_dataset/` directly with `torchvision.datasets.ImageFolder("processed_data/images_dataset", transform=...)` or read `processed_data/images_dataset/labels.csv`.
- **CNN Architecture, Training & Evaluation (Tasks 4–6):**
  3 classes: `Shot` (271), `Pass` (86), `Normal` (115) — 472 real football match images total.
- **RNN / LSTM / GRU (Task 7):**
  Load `processed_data/metrica/lstm_ready_trajectories_game1.csv` — columns are `Frame, Time_s, Player, X, Y` (normalized between `0` and `1`, no `NaN` values). Group by `Player` and slice into sequences of length `N` to predict the next `(X, Y)`.
- **Match Statistics & Analysis (Task 8):**
  Use `game1_tracking_home_clean.csv`, `game1_tracking_away_clean.csv`, and `game1_events_clean.csv` (and `game2_*` for a second match). Convert normalized coordinates to meters using `X_m = X * 105` and `Y_m = Y * 68`.
