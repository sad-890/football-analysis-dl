"""
Dataset Preparation Script - Football Match Images for CNN Classification
Organizes downloaded football match frames into:
  processed_data/images_dataset/
    ├── Shot/
    ├── Pass/
    └── Normal/
and writes processed_data/images_dataset/labels.csv for PyTorch Dataset/DataLoader.

Class assignment uses the YOLO annotations (ball, goalkeeper, player, referee):
  - Shot   : goalkeeper visible in frame (penalty-box / goal-mouth action)
  - Pass   : ball visible in open play with players (no goalkeeper)
  - Normal : general match scene / midfield buildup
"""

import csv
import shutil
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_IMG_ROOT = BASE_DIR / "video_data" / "football_frames_raw" / "data"
OUT_IMG_ROOT = BASE_DIR / "processed_data" / "images_dataset"

# Standard Roboflow football-player-detection class IDs:
# 0: ball, 1: goalkeeper, 2: player, 3: referee
BALL_ID = 0
GK_ID = 1


def classify_from_yolo_label(label_path: Path) -> str:
    if not label_path.exists():
        return "Normal"
    classes = set()
    with label_path.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if parts:
                try:
                    classes.add(int(parts[0]))
                except ValueError:
                    pass
    if GK_ID in classes:
        return "Shot"
    if BALL_ID in classes:
        return "Pass"
    return "Normal"


def main():
    for cls_name in ["Shot", "Pass", "Normal"]:
        (OUT_IMG_ROOT / cls_name).mkdir(parents=True, exist_ok=True)

    counts = {"Shot": 0, "Pass": 0, "Normal": 0}
    rows = []

    for split in ["train", "valid", "test"]:
        img_dir = RAW_IMG_ROOT / split / "images"
        lbl_dir = RAW_IMG_ROOT / split / "labels"
        if not img_dir.exists():
            continue

        for img_path in sorted(img_dir.glob("*.*")):
            if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            cls_name = classify_from_yolo_label(lbl_path)

            counts[cls_name] += 1
            new_name = f"{cls_name.lower()}_{counts[cls_name]:04d}{img_path.suffix.lower()}"
            dest_path = OUT_IMG_ROOT / cls_name / new_name
            shutil.copy2(img_path, dest_path)

            rows.append(
                {
                    "filename": f"{cls_name}/{new_name}",
                    "label": cls_name,
                    "source_split": split,
                }
            )

    csv_path = OUT_IMG_ROOT / "labels.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["filename", "label", "source_split"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"Organized {len(rows)} football images into {OUT_IMG_ROOT}:")
    for k, v in counts.items():
        print(f"  - {k}: {v} images")
    print(f"Saved labels index: {csv_path}")


if __name__ == "__main__":
    main()
