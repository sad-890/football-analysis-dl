"""
Stage 2: Frame Extraction from Match Video using OpenCV.
Usage:
    python extract_frames.py --video path/to/match.mp4 --out ../video_data/extracted_frames --every 25
"""

import argparse
from pathlib import Path
import cv2


def extract_frames(video_path: str, output_dir: str, every_n_frames: int = 25, max_frames: int = 500):
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video file: {video_path}")

    frame_idx = 0
    saved_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % every_n_frames == 0:
            filename = out_path / f"frame_{frame_idx:06d}.jpg"
            cv2.imwrite(str(filename), frame)
            saved_count += 1
            if saved_count >= max_frames:
                break

        frame_idx += 1

    cap.release()
    print(f"Extracted {saved_count} frames to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract frames from a football match video.")
    parser.add_argument("--video", required=True, help="Path to input .mp4 video")
    parser.add_argument("--out", default="../video_data/extracted_frames", help="Output folder for frames")
    parser.add_argument("--every", type=int, default=25, help="Save 1 frame every N frames (25 = ~1 fps)")
    parser.add_argument("--max_frames", type=int, default=500, help="Maximum number of frames to extract")
    args = parser.parse_args()
    extract_frames(args.video, args.out, args.every, args.max_frames)
