"""
Downloads 100 real football match frames into processed_data/images_dataset/Normal
to balance the CNN classes, then rebuilds labels.csv.
"""

import csv
import json
import urllib.request
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent / "processed_data" / "images_dataset"
NORMAL_DIR = BASE / "Normal"


def main():
    NORMAL_DIR.mkdir(parents=True, exist_ok=True)
    api_url = "https://huggingface.co/api/datasets/Imran1/football-card-detection-frames/tree/main/kaggle_matches"
    with urllib.request.urlopen(api_url) as resp:
        items = json.loads(resp.read().decode("utf-8"))

    pngs = [it["path"] for it in items if it["path"].lower().endswith((".png", ".jpg"))][:100]
    existing = len(list(NORMAL_DIR.glob("*.*")))
    added = 0

    for p in pngs:
        url = f"https://huggingface.co/datasets/Imran1/football-card-detection-frames/resolve/main/{p}"
        existing += 1
        out = NORMAL_DIR / f"normal_{existing:04d}.png"
        try:
            urllib.request.urlretrieve(url, out)
            added += 1
        except Exception as e:
            print(f"Skipped {p}: {e}")

    rows = []
    counts = {}
    for cls in ["Shot", "Pass", "Normal"]:
        cls_dir = BASE / cls
        files = sorted([f for f in cls_dir.glob("*.*") if f.suffix.lower() in {".jpg", ".jpeg", ".png"}])
        counts[cls] = len(files)
        for f in files:
            rows.append({"filename": f"{cls}/{f.name}", "label": cls})

    with (BASE / "labels.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["filename", "label"])
        w.writeheader()
        w.writerows(rows)

    print(f"Added {added} Normal match frames.")
    print("Updated class counts:", counts, "Total:", sum(counts.values()))


if __name__ == "__main__":
    main()
