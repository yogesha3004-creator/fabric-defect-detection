"""Local runner for the Fabric Defect Detection notebook workflow.

Usage:
  python run_all.py                           # Run full evaluation & save output grids to outputs/
  python run_all.py --image path/to/img.jpg   # Inspect a single fabric photo
  python run_all.py --video path/to/vid.mp4   # Inspect a fabric video (with accuracy & quality)
"""

import argparse
from pathlib import Path
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from detectors import (
    analyze_video,
    assess_image_quality,
    count_spots_fixed,
    draw_boxes,
    draw_streaks,
    find_boxes,
    find_boxes_from_bgr,
    find_lines_v1,
    find_streaks_v4,
    list_raw_images,
    list_videos,
    segment_fabric_mask,
    streak_score,
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUT_DIR = BASE_DIR / "outputs"


def _resolve_folder(*candidates: str) -> Path:
    for name in candidates:
        p = DATA_DIR / name
        if p.exists() and list_raw_images(p):
            return p
    return DATA_DIR / candidates[0]


def run_evaluation() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    hole_files = list_raw_images(_resolve_folder("hole"))
    bs_files = list_raw_images(_resolve_folder("Broken stitch"))
    stain_files = list_raw_images(_resolve_folder("stain_zip", "stain"))
    line_files = list_raw_images(_resolve_folder("lines_zip", "lines"))
    good_files = list_raw_images(_resolve_folder("good"))
    video_files = list_videos(DATA_DIR / "videos")

    print("=== Stage A: Dataset Inventory ===")
    print(f"  hole (raw)         : {len(hole_files)}")
    print(f"  Broken stitch (raw): {len(bs_files)}")
    print(f"  stain (raw)        : {len(stain_files)}")
    print(f"  lines (raw)        : {len(line_files)}")
    print(f"  good (raw)         : {len(good_files)}")
    print(f"  videos             : {len(video_files)}")

    # Stage B: Hole Detection (Blocks 6, 10, 12, 13)
    if hole_files:
        print("\n=== Stage B: Hole Detection ===")
        print("Fixed threshold (Block 6):")
        for sens in (12, 8, 5):
            caught = sum(1 for p in hole_files if count_spots_fixed(p, sens) > 0)
            msg = f"  sens {sens:<2} | holes: {caught}/{len(hole_files)}"
            if good_files:
                wrong = sum(1 for p in good_files if count_spots_fixed(p, sens) > 0)
                msg += f" | good false alarms: {wrong}/{len(good_files)}"
            print(msg)

        print("\nPer-image MAD z-score (Block 12):")
        for zl in (6, 8, 10, 14):
            caught = sum(1 for p in hole_files if len(find_boxes(p, zl)[1]) > 0)
            msg = f"  z = {zl:<2}  | holes: {caught}/{len(hole_files)}"
            if good_files:
                wrong = sum(1 for p in good_files if len(find_boxes(p, zl)[1]) > 0)
                msg += f" | good false alarms: {wrong}/{len(good_files)}"
            print(msg)

        sample = hole_files[:10]
        cols = min(5, len(sample))
        rows = (len(sample) + cols - 1) // cols
        fig = plt.figure(figsize=(4 * cols, 4 * rows))
        for i, p in enumerate(sample):
            gray, boxes = find_boxes(p, z_limit=6.0)
            ax = fig.add_subplot(rows, cols, i + 1)
            ax.imshow(draw_boxes(gray, boxes))
            ax.set_title(f"{p.name} | boxes: {len(boxes)}")
            ax.axis("off")
        plt.tight_layout()
        hole_out = OUT_DIR / "hole_detections_z6.png"
        plt.savefig(hole_out, dpi=150)
        plt.close(fig)
        print(f"  Saved visualization: {hole_out}")

    # Stage C: Broken Stitch (Block 15)
    if bs_files:
        print("\n=== Stage C: Broken Stitch (Block 15: 1D Row/Col Streak Score) ===")
        bs_scores = [streak_score(p) for p in bs_files]
        good_scores = [streak_score(p) for p in good_files] if good_files else []
        for lim in (4, 6, 8, 10, 14):
            a = sum(1 for s in bs_scores if s > lim)
            msg = f"  z > {lim:<2} | broken stitch: {a}/{len(bs_files)}"
            if good_files:
                b = sum(1 for s in good_scores if s > lim)
                msg += f" | good false alarms: {b}/{len(good_files)}"
            print(msg)

    # Stage D1: Stain with Hole Detector (Block 17)
    if stain_files:
        print("\n=== Stage D1: Stain (Block 17: Reused Hole Detector, z=6) ===")
        caught = sum(1 for p in stain_files if len(find_boxes(p, 6.0)[1]) > 0)
        print(f"  stain flagged: {caught}/{len(stain_files)} ({round(100 * caught / len(stain_files))}%)")
        sample = stain_files[:5]
        fig = plt.figure(figsize=(4 * len(sample), 4))
        for i, p in enumerate(sample):
            gray, boxes = find_boxes(p, z_limit=6.0)
            ax = fig.add_subplot(1, len(sample), i + 1)
            ax.imshow(draw_boxes(gray, boxes))
            ax.set_title(f"{p.name} | boxes: {len(boxes)}")
            ax.axis("off")
        plt.tight_layout()
        stain_out = OUT_DIR / "stain_detections_z6.png"
        plt.savefig(stain_out, dpi=150)
        plt.close(fig)
        print(f"  Saved visualization: {stain_out}")

    # Stage D2: Lines (Blocks 18, 23, 24)
    if line_files:
        print("\n=== Stage D2: Lines ===")
        print("Line finder v1 (Block 18):")
        for zl in (4, 6, 8, 10):
            n = sum(1 for p in line_files if len(find_lines_v1(p, zl)[2]) > 0)
            print(f"  z > {zl:<2} | lines: {n}/{len(line_files)}")

        print("\nLine finder v4 (Blocks 23 & 24):")
        for zl in (3, 4, 5, 6, 8):
            n = sum(1 for p in line_files if len(find_streaks_v4(p, zl)[2]) > 0)
            msg = f"  z > {zl:<2} | lines: {n}/{len(line_files)}"
            if good_files:
                w = sum(1 for p in good_files if len(find_streaks_v4(p, zl)[2]) > 0)
                msg += f" | good false alarms: {w}/{len(good_files)}"
            print(msg)

        sample = line_files[:10]
        cols = min(5, len(sample))
        rows = (len(sample) + cols - 1) // cols
        fig = plt.figure(figsize=(4 * cols, 4 * rows))
        for i, p in enumerate(sample):
            gray, safe, found = find_streaks_v4(p, z_limit=4.0)
            ax = fig.add_subplot(rows, cols, i + 1)
            ax.imshow(draw_streaks(gray, safe, found))
            ax.set_title(f"{p.name[:18]} | streaks: {len(found)}")
            ax.axis("off")
        plt.tight_layout()
        lines_out = OUT_DIR / "lines_v4_detections_z4.png"
        plt.savefig(lines_out, dpi=150)
        plt.close(fig)
        print(f"  Saved visualization: {lines_out}")

    if video_files:
        print("\n=== Stage E: Videos (data/videos) ===")
        for vp in video_files:
            inspect_single_video(vp, expected_label="auto")

    if not good_files:
        print(
            "\n[INFO] Good-fabric false-alarm counts were skipped because data/good/ is empty.\n"
            "       Drop 'good defect.zip' into data/ and re-run download_data.py to enable them."
        )


def inspect_single_image(img_path: Path) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if not img_path.exists():
        raise FileNotFoundError(f"Image not found: {img_path}")
    bgr = cv2.imread(str(img_path))
    if bgr is None:
        raise ValueError(f"Could not read image: {img_path}")
    fmask, _, _ = segment_fabric_mask(bgr)
    qual = assess_image_quality(bgr, fabric_mask=fmask)
    gray_h, boxes, safe_h = find_boxes_from_bgr(bgr, z_limit=6.0)
    gray_l, safe, streaks = find_streaks_v4(img_path, z_limit=4.0)
    bs_z = streak_score(img_path)

    print(f"=== Single Image Inspection: {img_path.name} ===")
    print(f"  Hole/spot boxes (z=6) : {len(boxes)}")
    print(f"  Line streaks v4 (z=4) : {len(streaks)} {[(k, w, h) for k, _, _, w, h in streaks]}")
    print(f"  Broken-stitch z-score : {bs_z:.2f}")
    print(
        f"  Image Quality         : {qual['score']}/100 ({qual['grade']}) "
        f"[Sharp={qual['sharpness']}, Luma={qual['brightness']}, Std={qual['contrast']}]"
    )

    fig = plt.figure(figsize=(12, 5))
    ax1 = fig.add_subplot(1, 2, 1)
    ax1.imshow(draw_boxes(gray_h, boxes, safe_mask=safe_h))
    ax1.set_title(f"Hole Detector (z=6) | boxes: {len(boxes)}")
    ax1.axis("off")

    ax2 = fig.add_subplot(1, 2, 2)
    ax2.imshow(draw_streaks(gray_l, safe, streaks))
    ax2.set_title(f"Line Finder v4 (z=4) | streaks: {len(streaks)}")
    ax2.axis("off")

    plt.tight_layout()
    out_file = OUT_DIR / f"inspect_{img_path.stem}.png"
    plt.savefig(out_file, dpi=150)
    plt.close(fig)
    print(f"  Saved result image: {out_file}")


def inspect_single_video(video_path: Path, expected_label: str = "auto", sample_fps: float = 2.0) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")
    res = analyze_video(
        video_path, z_hole=6.0, z_line=4.0, sample_fps=sample_fps, expected_label=expected_label
    )
    q = res["quality"]
    acc_str = (
        f"{res['accuracy_pct']}% (vs '{expected_label}')"
        if res["accuracy_pct"] is not None
        else f"{res['consistency_pct']}% consistency (pass --expected for accuracy)"
    )
    print(f"=== Video Inspection: {video_path.name} ===")
    print(f"  Resolution / FPS      : {res['resolution']} @ {res['fps']} fps ({res['duration_s']}s)")
    print(f"  Sampled Frames        : {res['sampled_frames']}")
    print(f"  Hole Flagged Frames   : {res['hole_flagged_frames']}/{res['sampled_frames']}")
    print(f"  Line Flagged Frames   : {res['line_flagged_frames']}/{res['sampled_frames']}")
    print(f"  Video Accuracy        : {acc_str}")
    print(
        f"  Image Quality         : {q['score']}/100 ({q['grade']}) "
        f"[Sharp={q['sharpness']}, Luma={q['brightness']}, Std={q['contrast']}]"
    )

    prev = res["preview"]
    fig = plt.figure(figsize=(14, 5))
    for idx, (title, img) in enumerate(
        [
            (f"Peak Frame #{prev['frame_idx']} ({prev['time_sec']}s)", prev["orig_rgb"]),
            (f"Hole Detector | boxes: {prev['hole_boxes']}", prev["hole_rgb"]),
            (f"Line Finder v4 | streaks: {prev['line_streaks']}", prev["line_rgb"]),
        ],
        1,
    ):
        ax = fig.add_subplot(1, 3, idx)
        ax.imshow(img)
        ax.set_title(title)
        ax.axis("off")
    plt.tight_layout()
    out_file = OUT_DIR / f"video_{video_path.stem}.png"
    plt.savefig(out_file, dpi=150)
    plt.close(fig)
    print(f"  Saved peak-frame preview: {out_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Fabric Defect Detection locally.")
    parser.add_argument("--image", type=Path, help="Optional single fabric photo to inspect")
    parser.add_argument("--video", type=Path, help="Optional fabric video to inspect")
    parser.add_argument(
        "--expected",
        default="auto",
        choices=["auto", "defect", "hole", "lines", "broken_stitch", "good"],
        help="Expected ground-truth label for video accuracy calculation",
    )
    parser.add_argument("--sample-fps", type=float, default=2.0, help="Frames per second to sample")
    args = parser.parse_args()
    if args.image:
        inspect_single_image(args.image)
    elif args.video:
        inspect_single_video(args.video, expected_label=args.expected, sample_fps=args.sample_fps)
    else:
        run_evaluation()
