"""Local web UI for the Fabric Defect Detection application.

Supports both still images and video files, reporting detection accuracy
and no-reference image quality metrics in separate columns.
"""

import argparse
import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import tempfile
import threading
import time
from urllib.parse import parse_qs, urlparse
import zipfile
import cv2
import numpy as np

from dataset_matcher import get_comparator
from detectors import (
    analyze_video,
    assess_image_quality,
    count_spots_fixed_from_bgr,
    draw_boxes,
    draw_streaks,
    find_boxes_from_bgr,
    find_boxes_multi,
    find_lines_v1_from_bgr,
    find_streaks_v4_from_bgr,
    find_streaks_v4_multi,
    inspect_frame_with_dataset,
    list_raw_images,
    list_videos,
    segment_fabric_mask,
    streak_score_from_bgr,
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
VIDEOS_DIR = DATA_DIR / "videos"

FOLDER_ALIASES = {
    "hole": ["hole"],
    "Broken stitch": ["Broken stitch"],
    "lines": ["lines_zip", "lines"],
    "stain": ["stain_zip", "stain"],
    "good": ["good"],
}


def _get_folder_files(category: str) -> list[Path]:
    if category == "videos":
        return list_videos(VIDEOS_DIR)
    for name in FOLDER_ALIASES.get(category, [category]):
        p = DATA_DIR / name
        files = list_raw_images(p)
        if files:
            return files
    return []


def _img_rgb_to_data_url(rgb: np.ndarray) -> str:
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        raise RuntimeError("Failed to encode PNG")
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _parse_roi_box(qs: dict) -> tuple[float, float, float, float] | None:
    raw = qs.get("roi", [""])[0].strip()
    if not raw:
        return None
    parts = [float(x) for x in raw.split(",")]
    if len(parts) != 4:
        return None
    rx, ry, rw, rh = parts
    if rw < 0.05 or rh < 0.05:
        return None
    return (max(0.0, min(0.95, rx)), max(0.0, min(0.95, ry)), min(1.0, rw), min(1.0, rh))


def _run_inspect_image(
    img_path: Path,
    z_hole: float,
    z_line: float,
    expected_label: str = "auto",
    roi_box: tuple[float, float, float, float] | None = None,
    use_ai_lock: bool = True,
) -> dict:
    orig_bgr = cv2.imread(str(img_path))
    if orig_bgr is None:
        raise ValueError(f"Could not decode image: {img_path.name}")

    res = inspect_frame_with_dataset(
        orig_bgr,
        z_hole=z_hole,
        z_line=z_line,
        roi_box=roi_box,
        use_ai_lock=use_ai_lock,
    )
    dm = res["dataset_match"]
    nh = len(res["hole_boxes"])
    nl = len(res["line_streaks"])
    bs_z = res["broken_stitch_z"]

    if expected_label == "auto":
        acc_text = "Unlabeled (select expected label)"
    else:
        any_defect = res["flagged"] or nh > 0 or nl > 0
        pred = str(dm["pred_class"]) if res["flagged"] else ""
        matched = (
            (nh > 0 or pred == "hole") if expected_label == "hole"
            else (nl > 0 or pred == "lines") if expected_label == "lines"
            else (bs_z > 4.0 or pred == "Broken stitch") if expected_label == "broken_stitch"
            else (nh > 0 or pred == "stain") if expected_label == "stain"
            else any_defect if expected_label == "defect"
            else (not any_defect)
        )
        acc_text = "100.0% (Match)" if matched else "0.0% (Mismatch)"

    return {
        "media_type": "image",
        "filename": img_path.name,
        "orig_shape": list(orig_bgr.shape),
        "is_fabric": res["is_fabric"],
        "fabric_area_pct": res["fabric_area_pct"],
        "rejected_machine_boxes": res["rejected_machine_boxes"],
        "flagged": res["flagged"],
        "z_hole": z_hole,
        "z_line": z_line,
        "hole_boxes": nh,
        "hole_labels": res["hole_labels"],
        "streaks": [{"kind": k, "x": x, "y": y, "w": w, "h": h} for k, x, y, w, h in res["line_streaks"]],
        "broken_stitch_z": bs_z,
        "dataset_match": dm,
        "accuracy_display": acc_text,
        "quality": res["quality"],
        "images": {
            "original": _img_rgb_to_data_url(res["orig_rgb"]),
            "hole": _img_rgb_to_data_url(res["hole_rgb"]),
            "lines": _img_rgb_to_data_url(res["line_rgb"]),
        },
    }


def _run_inspect_video(
    video_path: Path,
    z_hole: float,
    z_line: float,
    sample_fps: float,
    expected_label: str,
    roi_box: tuple[float, float, float, float] | None = None,
    use_ai_lock: bool = True,
) -> dict:
    res = analyze_video(
        video_path=video_path,
        z_hole=z_hole,
        z_line=z_line,
        sample_fps=sample_fps,
        expected_label=expected_label,
        roi_box=roi_box,
        use_ai_lock=use_ai_lock,
    )
    prev = res.pop("preview")
    if res["accuracy_pct"] is not None:
        acc_display = f"{res['accuracy_pct']}% (vs '{expected_label}')"
    else:
        acc_display = f"{res['consistency_pct']}% stability (select expected label for accuracy)"

    res["media_type"] = "video"
    res["accuracy_display"] = acc_display
    res["preview_meta"] = {
        "frame_idx": prev["frame_idx"],
        "time_sec": prev["time_sec"],
        "hole_boxes": prev["hole_boxes"],
        "line_streaks": prev["line_streaks"],
    }
    res["images"] = {
        "original": _img_rgb_to_data_url(prev["orig_rgb"]),
        "hole": _img_rgb_to_data_url(prev["hole_rgb"]),
        "lines": _img_rgb_to_data_url(prev["line_rgb"]),
    }
    return res


def _format_acc(caught: int, total_pos: int, wrong: int | None, total_neg: int) -> str:
    if wrong is not None and total_neg > 0:
        overall = round(100.0 * (caught + (total_neg - wrong)) / (total_pos + total_neg), 1)
        recall = round(100.0 * caught / total_pos, 1)
        return f"{overall}% overall ({recall}% recall)"
    recall = round(100.0 * caught / total_pos, 1)
    return f"{recall}% class catch (need good set for overall)"


_BENCHMARK_LOCK = threading.Lock()
_BENCHMARK_STATE: dict = {"status": "idle", "stage": "", "key": None, "data": None, "error": None}


def _benchmark_cache_key() -> tuple:
    hole_files = _get_folder_files("hole")
    bs_files = _get_folder_files("Broken stitch")
    stain_files = _get_folder_files("stain")
    line_files = _get_folder_files("lines")
    good_files = _get_folder_files("good")
    video_files = _get_folder_files("videos")
    return (
        len(hole_files),
        len(bs_files),
        len(stain_files),
        len(line_files),
        len(good_files),
        tuple((v.name, v.stat().st_mtime_ns) for v in video_files[:10]),
    )


def _load_bgr_list(files: list[Path], max_quality_samples: int = 10) -> tuple[list[np.ndarray], dict]:
    imgs = []
    step = max(1, len(files) // max_quality_samples) if files else 1
    q_indices = set(range(0, len(files), step)[:max_quality_samples])
    quals = []
    for i, p in enumerate(files):
        im = cv2.imread(str(p))
        if im is None:
            continue
        small = cv2.resize(im, (640, 480)) if im.shape[:2] != (480, 640) else im
        if i in q_indices:
            fmask, _, _ = segment_fabric_mask(small)
            quals.append(assess_image_quality(im, fabric_mask=fmask))
        imgs.append(small)
    if not quals:
        q = {"score": None, "grade": "-", "sharpness": None, "brightness": None, "contrast": None}
    else:
        avg_q = round(float(np.mean([x["score"] for x in quals])), 1)
        q = {
            "score": avg_q,
            "grade": "Good" if avg_q >= 70.0 else "Fair" if avg_q >= 45.0 else "Poor",
            "sharpness": round(float(np.mean([x["sharpness"] for x in quals])), 1),
            "brightness": round(float(np.mean([x["brightness"] for x in quals])), 1),
            "contrast": round(float(np.mean([x["contrast"] for x in quals])), 1),
        }
    return imgs, q


def _run_benchmark() -> dict:
    hole_files = _get_folder_files("hole")
    bs_files = _get_folder_files("Broken stitch")
    stain_files = _get_folder_files("stain")
    line_files = _get_folder_files("lines")
    good_files = _get_folder_files("good")
    video_files = _get_folder_files("videos")
    cache_key = _benchmark_cache_key()

    _BENCHMARK_STATE["stage"] = "Loading good images..."
    good_imgs, _ = _load_bgr_list(good_files) if good_files else ([], {})
    rows = []

    if hole_files:
        _BENCHMARK_STATE["stage"] = f"Analyzing Holes ({len(hole_files)} imgs)..."
        hole_imgs, q_hole = _load_bgr_list(hole_files)
        z_levels = (6.0, 8.0, 10.0, 14.0)
        hole_counts = {zl: 0 for zl in z_levels}
        fixed_caught = 0
        for im in hole_imgs:
            seg = segment_fabric_mask(im, margin=14)
            res = find_boxes_multi(im, z_levels, seg=seg)
            for zl in z_levels:
                if res[zl] > 0:
                    hole_counts[zl] += 1
            if count_spots_fixed_from_bgr(im, 12, seg=seg) > 0:
                fixed_caught += 1

        good_counts = {zl: 0 for zl in z_levels} if good_imgs else None
        fixed_wrong = 0 if good_imgs else None
        if good_imgs:
            for im in good_imgs:
                seg = segment_fabric_mask(im, margin=14)
                res = find_boxes_multi(im, z_levels, seg=seg)
                for zl in z_levels:
                    if res[zl] > 0:
                        good_counts[zl] += 1
                if count_spots_fixed_from_bgr(im, 12, seg=seg) > 0:
                    fixed_wrong += 1

        for zl in z_levels:
            caught = hole_counts[zl]
            wrong = good_counts[zl] if good_counts is not None else None
            rows.append(
                {
                    "defect": "Hole",
                    "method": f"MAD z-score (Block 12/13, z={int(zl)})",
                    "caught": f"{caught} / {len(hole_imgs)}",
                    "false_alarm": f"{wrong} / {len(good_imgs)}" if wrong is not None else "Need good defect.zip",
                    "accuracy": _format_acc(caught, len(hole_imgs), wrong, len(good_imgs)),
                    "image_quality": f"{q_hole['score']}/100 ({q_hole['grade']}) | Luma {q_hole['brightness']}",
                    "verdict": "Promising" if zl == 6.0 else "Stricter",
                }
            )
        rows.append(
            {
                "defect": "Hole",
                "method": "Fixed threshold (Block 6/10, sens=12)",
                "caught": f"{fixed_caught} / {len(hole_imgs)}",
                "false_alarm": f"{fixed_wrong} / {len(good_imgs)}" if fixed_wrong is not None else "Need good defect.zip",
                "accuracy": _format_acc(fixed_caught, len(hole_imgs), fixed_wrong, len(good_imgs)),
                "image_quality": f"{q_hole['score']}/100 ({q_hole['grade']}) | Luma {q_hole['brightness']}",
                "verdict": "High false alarms",
            }
        )

    if bs_files:
        _BENCHMARK_STATE["stage"] = f"Analyzing Broken Stitch ({len(bs_files)} imgs)..."
        bs_imgs, q_bs = _load_bgr_list(bs_files)
        bs_scores = [streak_score_from_bgr(im) for im in bs_imgs]
        good_scores = [streak_score_from_bgr(im) for im in good_imgs] if good_imgs else []
        for lim in (4, 6):
            caught = sum(1 for s in bs_scores if s > lim)
            wrong = sum(1 for s in good_scores if s > lim) if good_imgs else None
            rows.append(
                {
                    "defect": "Broken stitch",
                    "method": f"1D row/col z-score (Block 15, z>{lim})",
                    "caught": f"{caught} / {len(bs_imgs)}",
                    "false_alarm": f"{wrong} / {len(good_imgs)}" if wrong is not None else "Need good defect.zip",
                    "accuracy": _format_acc(caught, len(bs_imgs), wrong, len(good_imgs)),
                    "image_quality": f"{q_bs['score']}/100 ({q_bs['grade']}) | Sharp {q_bs['sharpness']}",
                    "verdict": "Does not work",
                }
            )

    if stain_files:
        _BENCHMARK_STATE["stage"] = f"Analyzing Stain ({len(stain_files)} imgs)..."
        stain_imgs, q_stain = _load_bgr_list(stain_files)
        caught = sum(1 for im in stain_imgs if len(find_boxes_from_bgr(im, 6.0)[1]) > 0)
        rows.append(
            {
                "defect": "Stain",
                "method": "Reused hole detector (Block 17, z=6)",
                "caught": f"{caught} / {len(stain_imgs)}",
                "false_alarm": "Not tested",
                "accuracy": _format_acc(caught, len(stain_imgs), None, 0),
                "image_quality": f"{q_stain['score']}/100 ({q_stain['grade']}) | Sharp {q_stain['sharpness']}",
                "verdict": "Weak / unproven",
            }
        )

    if line_files:
        _BENCHMARK_STATE["stage"] = f"Analyzing Lines ({len(line_files)} imgs)..."
        line_imgs, q_lines = _load_bgr_list(line_files)
        z_line_levels = (4.0, 6.0, 8.0)
        line_counts = {zl: 0 for zl in z_line_levels}
        n_v1 = 0
        for im in line_imgs:
            seg_line = segment_fabric_mask(im, margin=12)
            if len(find_lines_v1_from_bgr(im, 6.0, seg=seg_line)[2]) > 0:
                n_v1 += 1
            res = find_streaks_v4_multi(im, z_line_levels, seg=seg_line)
            for zl in z_line_levels:
                if res[zl] > 0:
                    line_counts[zl] += 1

        good_line_counts = {zl: 0 for zl in z_line_levels} if good_imgs else None
        if good_imgs:
            for im in good_imgs:
                res = find_streaks_v4_multi(im, z_line_levels)
                for zl in z_line_levels:
                    if res[zl] > 0:
                        good_line_counts[zl] += 1

        rows.append(
            {
                "defect": "Lines",
                "method": "Line finder v1 (Block 18, z>6)",
                "caught": f"{n_v1} / {len(line_imgs)}",
                "false_alarm": "Not tested",
                "accuracy": _format_acc(n_v1, len(line_imgs), None, 0),
                "image_quality": f"{q_lines['score']}/100 ({q_lines['grade']}) | Sharp {q_lines['sharpness']}",
                "verdict": "Superseded",
            }
        )
        for zl in z_line_levels:
            n_v4 = line_counts[zl]
            wrong = good_line_counts[zl] if good_line_counts is not None else None
            rows.append(
                {
                    "defect": "Lines",
                    "method": f"Line finder v4 (Block 23/24, z>{int(zl)})",
                    "caught": f"{n_v4} / {len(line_imgs)}",
                    "false_alarm": f"{wrong} / {len(good_imgs)}" if wrong is not None else "Need good defect.zip",
                    "accuracy": _format_acc(n_v4, len(line_imgs), wrong, len(good_imgs)),
                    "image_quality": f"{q_lines['score']}/100 ({q_lines['grade']}) | Sharp {q_lines['sharpness']}",
                    "verdict": "High false alarms on good cloth",
                }
            )

    for vp in video_files[:10]:
        vr = analyze_video(vp, z_hole=6.0, z_line=4.0, sample_fps=2.0, expected_label="auto")
        vq = vr["quality"]
        rows.append(
            {
                "defect": f"Video: {vp.name}",
                "method": f"Video scan ({vr['sampled_frames']} frames @ {vr['fps']} fps)",
                "caught": f"{vr['any_defect_frames']} / {vr['sampled_frames']} frames",
                "false_alarm": "-",
                "accuracy": f"{vr['consistency_pct']}% consistency",
                "image_quality": f"{vq['score']}/100 ({vq['grade']}) | Sharp {vq['sharpness']}",
                "verdict": "Video scanned",
            }
        )

    out = {"rows": rows}
    with _BENCHMARK_LOCK:
        _BENCHMARK_STATE["key"] = cache_key
        _BENCHMARK_STATE["data"] = out
        _BENCHMARK_STATE["status"] = "done"
        _BENCHMARK_STATE["stage"] = "Done"
    return out


def _benchmark_worker() -> None:
    try:
        _run_benchmark()
    except Exception as exc:
        with _BENCHMARK_LOCK:
            _BENCHMARK_STATE["status"] = "error"
            _BENCHMARK_STATE["error"] = str(exc)


def _get_benchmark_status() -> dict:
    key = _benchmark_cache_key()
    with _BENCHMARK_LOCK:
        if _BENCHMARK_STATE["status"] == "done" and _BENCHMARK_STATE["key"] == key:
            return {"status": "done", "rows": _BENCHMARK_STATE["data"]["rows"]}
        if _BENCHMARK_STATE["status"] == "running":
            return {"status": "running", "stage": _BENCHMARK_STATE["stage"] or "Running..."}
        if _BENCHMARK_STATE["status"] == "error":
            err = _BENCHMARK_STATE["error"]
            _BENCHMARK_STATE["status"] = "idle"
            _BENCHMARK_STATE["error"] = None
            return {"status": "error", "error": err}
        _BENCHMARK_STATE["status"] = "running"
        _BENCHMARK_STATE["stage"] = "Starting benchmark..."
        threading.Thread(target=_benchmark_worker, daemon=True).start()
        return {"status": "running", "stage": _BENCHMARK_STATE["stage"]}


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Tiruppur Knitting R&D — Fabric Defect Detector (Images + Video)</title>
<style>
  :root {
    --bg: #0f172a; --card: #1e293b; --muted: #94a3b8; --text: #f1f5f9;
    --accent: #38bdf8; --ok: #22c55e; --warn: #f59e0b; --bad: #ef4444; --border: #334155;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; background: var(--bg); color: var(--text); line-height: 1.5; }
  header {
    background: #020617; border-bottom: 1px solid var(--border);
    padding: 18px 28px; display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px;
  }
  header h1 { margin: 0; font-size: 1.25rem; }
  header p { margin: 2px 0 0; color: var(--muted); font-size: 0.88rem; }
  main { max-width: 1320px; margin: 24px auto; padding: 0 20px 48px; display: grid; gap: 20px; }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 18px 20px; }
  .card h2 { margin: 0 0 12px; font-size: 1.05rem; }
  .grid-stats { display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 12px; }
  .stat { background: #0f172a; border: 1px solid var(--border); border-radius: 10px; padding: 12px 14px; }
  .stat .label { color: var(--muted); font-size: 0.8rem; text-transform: uppercase; letter-spacing: .04em; }
  .stat .val { font-size: 1.5rem; font-weight: 700; margin-top: 2px; }
  .controls { display: flex; flex-wrap: wrap; gap: 12px; align-items: center; }
  select, input[type="file"], input[type="number"], button {
    background: #0f172a; color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 8px 12px; font-size: 0.9rem;
  }
  button { background: var(--accent); color: #020617; font-weight: 600; border: none; cursor: pointer; }
  button.secondary { background: #334155; color: var(--text); }
  button:disabled { opacity: 0.55; cursor: wait; }
  .slider-box { display: flex; align-items: center; gap: 8px; font-size: 0.9rem; }
  .views { display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 16px; margin-top: 16px; }
  .view-box { background: #0f172a; border: 1px solid var(--border); border-radius: 10px; overflow: hidden; }
  .view-box header { background: #111827; padding: 10px 14px; border-bottom: 1px solid var(--border); font-size: 0.9rem; font-weight: 600; }
  .view-box img { width: 100%; display: block; background: #000; min-height: 200px; object-fit: contain; }
  .pill { display: inline-block; padding: 3px 9px; border-radius: 999px; font-size: 0.78rem; font-weight: 600; }
  .pill.ok { background: rgba(34,197,94,.18); color: #86efac; }
  .pill.warn { background: rgba(245,158,11,.18); color: #fcd34d; }
  .pill.bad { background: rgba(239,68,68,.18); color: #fca5a5; }
  table { width: 100%; border-collapse: collapse; margin-top: 12px; font-size: 0.88rem; }
  th, td { text-align: left; padding: 10px 12px; border-bottom: 1px solid var(--border); vertical-align: middle; }
  th { color: var(--muted); font-weight: 600; }
  .note { color: var(--muted); font-size: 0.85rem; margin-top: 8px; }
  .drop {
    border: 1px dashed var(--accent); border-radius: 10px; padding: 14px;
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px;
    background: rgba(56,189,248,.05);
  }
  .scroll-table { max-height: 300px; overflow-y: auto; border: 1px solid var(--border); border-radius: 8px; margin-top: 12px; }
  .scroll-table table { margin-top: 0; }
</style>
</head>
<body>
<header>
  <div>
    <h1>Fabric Defect Detection — Images & Video Inspector</h1>
    <p>Tiruppur Knitting Plant R&D • Accuracy & Image Quality Reporting</p>
  </div>
  <div id="statusBadge" class="pill ok">Local Server Ready</div>
</header>

<main>
  <section class="card">
    <h2>1. Dataset Inventory</h2>
    <div class="grid-stats" id="inventoryGrid"></div>
    <div class="drop" style="margin-top:14px;">
      <div>
        <strong>Optional: Upload <code>good defect.zip</code></strong>
        <div class="note" style="margin:2px 0 0;">Unlocks false-alarm counts and overall accuracy % on defect-free fabric.</div>
      </div>
      <div class="controls">
        <input type="file" id="zipInput" accept=".zip" />
        <button class="secondary" onclick="uploadGoodZip()">Extract to data/good</button>
      </div>
    </div>
  </section>

  <section class="card">
    <h2>2. Inspect Any Fabric Image or Video</h2>
    <div class="controls">
      <select id="catSelect" onchange="loadSamples()">
        <option value="hole">hole (images)</option>
        <option value="Broken stitch">Broken stitch (images)</option>
        <option value="lines">lines (images)</option>
        <option value="stain">stain (images)</option>
        <option value="good">good (images)</option>
        <option value="videos">videos (data/videos)</option>
      </select>
      <select id="fileSelect" style="min-width:220px;"></select>
      <button onclick="inspectSelected()">Inspect Selected</button>
    </div>

    <div class="drop" style="margin-top:12px;">
      <div class="controls">
        <strong>Upload Image or Video:</strong>
        <input type="file" id="mediaInput" accept="image/*,video/*,.mp4,.avi,.mov,.mkv,.webm,.m4v" onchange="inspectUpload()" />
        <button id="uploadInspectBtn" onclick="inspectUpload()">Inspect</button>
        <button id="liveCamBtn" class="secondary" onclick="toggleLiveCamera()">Start Live Camera</button>
      </div>
      <div class="controls">
        <label class="slider-box">Expected Label (for Accuracy):
          <select id="expectedLabel">
            <option value="auto">Auto (Unlabeled)</option>
            <option value="defect">Defect Present</option>
            <option value="hole">Hole</option>
            <option value="lines">Lines</option>
            <option value="broken_stitch">Broken Stitch</option>
            <option value="stain">Stain</option>
            <option value="good">Defect-Free (Good)</option>
          </select>
        </label>
        <label class="slider-box">Video Sample FPS:
          <input type="number" id="sampleFps" value="2" min="0.5" max="10" step="0.5" style="width:74px;" />
        </label>
      </div>
    </div>

    <div class="controls" style="margin-top:14px;">
      <label class="slider-box">
        <input type="checkbox" id="aiFabricLock" checked />
        <strong>AI Fabric-Only Lock</strong> (rejects machine parts vs. dataset)
      </label>
      <label class="slider-box">Hole z-limit:
        <input type="range" id="zHole" min="3" max="14" step="1" value="6" oninput="zHoleVal.textContent=this.value" />
        <strong id="zHoleVal">6</strong>
      </label>
      <label class="slider-box">Line v4 z-limit:
        <input type="range" id="zLine" min="2" max="10" step="1" value="4" oninput="zLineVal.textContent=this.value" />
        <strong id="zLineVal">4</strong>
      </label>
      <button class="secondary" onclick="clearRoiBox()">Clear Fabric Box</button>
      <button class="secondary" onclick="saveCurrentAsGood()" title="Save the current fabric-only view to data/good so the dataset learns your clean fabric">Save Current Fabric as Good</button>
      <span id="roiBadge" class="note" style="margin:0;">ROI: Auto Fabric Lock</span>
      <span id="uploadProgress" class="note" style="margin:0;"></span>
    </div>

    <div id="liveCamWrap" style="display:none; margin-top:12px; align-items:center; gap:12px; flex-wrap:wrap;">
      <video id="liveVideo" autoplay playsinline muted style="width:280px; border-radius:8px; border:1px solid var(--accent); background:#000;"></video>
      <div class="note" style="margin:0;">Live camera active — analyzing fabric frames every 0.8s (machine parts filtered out via dataset embeddings + optional manual Fabric Box).</div>
    </div>

    <div id="inspectMetricsBox" style="display:none; margin-top:14px;">
      <table>
        <thead>
          <tr>
            <th>File</th>
            <th>Type</th>
            <th>Fabric / Machine Filter</th>
            <th>Dataset Match (810 imgs)</th>
            <th>Holes / Lines Flagged</th>
            <th>Accuracy</th>
            <th>Image Quality</th>
          </tr>
        </thead>
        <tbody id="inspectMetricsBody"></tbody>
      </table>
    </div>

    <div class="views" id="viewsBox" style="display:none;">
      <div class="view-box">
        <header id="origHeader">Original (Drag on image to lock Fabric Box)</header>
        <div id="origDrawWrap" style="position:relative; cursor:crosshair; user-select:none;">
          <img id="imgOrig" alt="Original" draggable="false" />
          <canvas id="roiCanvas" style="position:absolute; inset:0; width:100%; height:100%; pointer-events:none;"></canvas>
        </div>
      </div>
      <div class="view-box">
        <header id="holeHeader">Hole / Spot Detector (Green = Fabric Only)</header>
        <img id="imgHole" alt="Hole Detector" />
      </div>
      <div class="view-box">
        <header id="lineHeader">Line Finder v4 (Green = Fabric Only | Red=V, Blue=H, Yellow=D)</header>
        <img id="imgLines" alt="Line Finder v4" />
      </div>
    </div>

    <div id="videoTimelineBox" style="display:none;">
      <h3 style="margin:18px 0 6px; font-size:0.95rem;">Video Frame-by-Frame Results</h3>
      <div class="scroll-table">
        <table>
          <thead>
            <tr>
              <th>Frame #</th>
              <th>Time (s)</th>
              <th>Fabric %</th>
              <th>Dataset Match</th>
              <th>Hole / Line</th>
              <th>Frame Accuracy</th>
              <th>Image Quality</th>
            </tr>
          </thead>
          <tbody id="videoTimelineBody"></tbody>
        </table>
      </div>
    </div>
  </section>

  <section class="card">
    <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px;">
      <h2 style="margin:0;">3. Full Notebook Benchmark (Blocks 6–24 + Videos)</h2>
      <button id="benchBtn" onclick="runBenchmark()">Run Benchmark on Local Data</button>
    </div>
    <p class="note">Includes separate <strong>Accuracy</strong> and <strong>Image Quality</strong> columns across all local datasets (and any videos placed in <code>data/videos/</code>).</p>
    <div id="benchResult"></div>
  </section>
</main>

<script>
function qualityBadge(q) {
  if (!q || q.score === null) return '-';
  const cls = q.grade === 'Good' ? 'ok' : (q.grade === 'Fair' ? 'warn' : 'bad');
  return `<span class="pill ${cls}">${q.score}/100 (${q.grade})</span> <span class="note">Sharp ${q.sharpness} • Luma ${q.brightness} • Std ${q.contrast}</span>`;
}

async function loadSummary() {
  const res = await fetch('/api/summary');
  const data = await res.json();
  const grid = document.getElementById('inventoryGrid');
  grid.innerHTML = '';
  for (const [k, v] of Object.entries(data.counts)) {
    const unit = k === 'videos' ? 'videos' : 'raw images';
    grid.innerHTML += `<div class="stat"><div class="label">${k}</div><div class="val">${v}</div><div class="note" style="margin:0;">${unit}</div></div>`;
  }
}

async function loadSamples() {
  const cat = document.getElementById('catSelect').value;
  const res = await fetch('/api/list?category=' + encodeURIComponent(cat));
  const data = await res.json();
  const sel = document.getElementById('fileSelect');
  sel.innerHTML = '';
  if (data.files.length === 0) {
    sel.innerHTML = '<option value="">(no files in folder)</option>';
    return;
  }
  data.files.forEach(f => {
    const opt = document.createElement('option');
    opt.value = f; opt.textContent = f;
    sel.appendChild(opt);
  });
}

let ROI_BOX = null;
let LIVE_STREAM = null;
let LIVE_TIMER = null;
let LIVE_BUSY = false;

function roiQueryParams() {
  const ai = document.getElementById('aiFabricLock').checked ? '1' : '0';
  const r = ROI_BOX ? `&roi=${ROI_BOX.map(v => v.toFixed(3)).join(',')}` : '';
  return `&ai_lock=${ai}${r}`;
}

function drawRoiOverlay() {
  const wrap = document.getElementById('origDrawWrap');
  const canvas = document.getElementById('roiCanvas');
  canvas.width = wrap.clientWidth || 640;
  canvas.height = wrap.clientHeight || 480;
  const ctx = canvas.getContext('2d');
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (ROI_BOX) {
    const [rx, ry, rw, rh] = ROI_BOX;
    ctx.strokeStyle = '#22c55e';
    ctx.lineWidth = 2;
    ctx.strokeRect(rx * canvas.width, ry * canvas.height, rw * canvas.width, rh * canvas.height);
  }
}

function clearRoiBox() {
  ROI_BOX = null;
  document.getElementById('roiBadge').textContent = 'ROI: Auto Fabric Lock';
  drawRoiOverlay();
}

(function initRoiDraw() {
  let start = null;
  window.addEventListener('DOMContentLoaded', () => {
    const wrap = document.getElementById('origDrawWrap');
    wrap.addEventListener('mousedown', (e) => {
      const rect = wrap.getBoundingClientRect();
      start = [(e.clientX - rect.left) / rect.width, (e.clientY - rect.top) / rect.height];
    });
    window.addEventListener('mouseup', (e) => {
      if (!start) return;
      const rect = wrap.getBoundingClientRect();
      const ex = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
      const ey = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height));
      const x = Math.min(start[0], ex), y = Math.min(start[1], ey);
      const w = Math.abs(ex - start[0]), h = Math.abs(ey - start[1]);
      start = null;
      if (w >= 0.05 && h >= 0.05) {
        ROI_BOX = [x, y, w, h];
        document.getElementById('roiBadge').textContent = `ROI: Manual Box (${Math.round(w*100)}%×${Math.round(h*100)}%)`;
        drawRoiOverlay();
      }
    });
  });
})();

function renderInspect(d) {
  document.getElementById('inspectMetricsBox').style.display = 'block';
  document.getElementById('viewsBox').style.display = 'grid';
  document.getElementById('imgOrig').src = d.images.original;
  document.getElementById('imgHole').src = d.images.hole;
  document.getElementById('imgLines').src = d.images.lines;
  setTimeout(drawRoiOverlay, 30);

  const tbody = document.getElementById('inspectMetricsBody');
  const timelineBox = document.getElementById('videoTimelineBox');

  if (d.media_type === 'video') {
    const pm = d.preview_meta;
    const dm = d.dataset_match || {};
    document.getElementById('origHeader').textContent = `Peak Frame #${pm.frame_idx} (${pm.time_sec}s) — Drag to lock Fabric Box`;
    document.getElementById('holeHeader').textContent = `Hole / Spot Detector (z=${d.z_hole}) — ${pm.hole_boxes} box(es)`;
    document.getElementById('lineHeader').textContent = `Line Finder v4 (z=${d.z_line}) — ${pm.line_streaks} streak(s)`;

    const fabBadge = d.fabric_frames > 0
      ? `<span class="pill ok">${d.fabric_frames}/${d.sampled_frames} fabric frames</span> <span class="note">(${d.rejected_machine_boxes || 0} machine parts rejected)</span>`
      : `<span class="pill bad">No fabric found (machine only)</span>`;
    const dmBadge = `<span class="pill ${dm.pred_class === 'good' ? 'ok' : (String(dm.pred_class).includes('Non-fabric') ? 'bad' : 'warn')}">${dm.pred_class || '-'} (${dm.dataset_sim_pct || 0}% sim)</span>`;

    tbody.innerHTML = `<tr>
      <td><strong>${d.filename}</strong><div class="note" style="margin:0;">${d.resolution} • ${d.duration_s}s @ ${d.fps} fps</div></td>
      <td><span class="pill ok">Video</span></td>
      <td>${fabBadge}</td>
      <td>${dmBadge}</td>
      <td>Holes: ${d.hole_flagged_frames}/${d.sampled_frames} • Lines: ${d.line_flagged_frames}/${d.sampled_frames}</td>
      <td><strong>${d.accuracy_display}</strong></td>
      <td>${qualityBadge(d.quality)}</td>
    </tr>`;

    timelineBox.style.display = 'block';
    const tb = document.getElementById('videoTimelineBody');
    tb.innerHTML = '';
    for (const f of d.frames) {
      const mText = f.matched_expected === null ? (f.flagged ? '<span class="pill bad">Fault flagged</span>' : '<span class="pill ok">Clean</span>') : (f.matched_expected ? '<span class="pill ok">100% Match</span>' : '<span class="pill bad">0% Mismatch</span>');
      const fText = f.is_fabric ? `${f.fabric_area_pct}%` : '<span class="pill bad">Machine/No Fabric</span>';
      tb.innerHTML += `<tr>
        <td>${f.frame_idx}</td>
        <td>${f.time_sec}s</td>
        <td>${fText}</td>
        <td>${f.dataset_pred} (${f.dataset_sim_pct}%)</td>
        <td>H:${f.hole_boxes} / L:${f.line_streaks}</td>
        <td>${mText}</td>
        <td>${qualityBadge(f.quality)}</td>
      </tr>`;
    }
  } else {
    const dm = d.dataset_match || {};
    document.getElementById('origHeader').textContent = 'Original (Drag on image to lock Fabric Box)';
    document.getElementById('holeHeader').textContent = `Hole / Spot Detector (z=${d.z_hole}) — ${d.hole_boxes} box(es)`;
    document.getElementById('lineHeader').textContent = `Line Finder v4 (z=${d.z_line}) — ${d.streaks.length} streak(s)`;
    timelineBox.style.display = 'none';

    const fabBadge = d.is_fabric
      ? `<span class="pill ok">${d.fabric_area_pct}% fabric</span> <span class="note">(${d.rejected_machine_boxes || 0} machine rejected)</span>`
      : `<span class="pill bad">No fabric / Machine only</span>`;
    const faultState = !d.is_fabric ? 'Ignored (Not fabric)' : (d.flagged ? 'Fault Detected' : 'No Fault Inside Fabric');
    const dmBadge = `<span class="pill ${!d.is_fabric ? 'bad' : (d.flagged ? 'warn' : 'ok')}">${dm.pred_class || '-'} (${dm.dataset_sim_pct || 0}% sim)</span><div class="note" style="margin:2px 0 0;">${faultState} • ${dm.nearest_match || ''}</div>`;

    tbody.innerHTML = `<tr>
      <td><strong>${d.filename}</strong><div class="note" style="margin:0;">${d.orig_shape[1]}×${d.orig_shape[0]} • BS z=${d.broken_stitch_z}</div></td>
      <td><span class="pill warn">Image</span></td>
      <td>${fabBadge}</td>
      <td>${dmBadge}</td>
      <td>Holes: ${d.hole_boxes} • Lines: ${d.streaks.length}</td>
      <td><strong>${d.accuracy_display}</strong></td>
      <td>${qualityBadge(d.quality)}</td>
    </tr>`;
  }
}

async function inspectSelected() {
  const cat = document.getElementById('catSelect').value;
  const file = document.getElementById('fileSelect').value;
  if (!file) return;
  const zh = document.getElementById('zHole').value;
  const zl = document.getElementById('zLine').value;
  const exp = document.getElementById('expectedLabel').value;
  const sfps = document.getElementById('sampleFps').value;
  document.getElementById('uploadProgress').textContent = 'Analyzing...';
  try {
    const res = await fetch(`/api/inspect?category=${encodeURIComponent(cat)}&file=${encodeURIComponent(file)}&z_hole=${zh}&z_line=${zl}&expected=${encodeURIComponent(exp)}&sample_fps=${sfps}${roiQueryParams()}`);
    const d = await res.json();
    if (d.error) { alert(d.error); return; }
    renderInspect(d);
  } finally {
    document.getElementById('uploadProgress').textContent = '';
  }
}

async function inspectUpload() {
  const inp = document.getElementById('mediaInput');
  if (!inp.files.length) {
    alert('Please select an image or video file first.');
    return;
  }
  const btn = document.getElementById('uploadInspectBtn');
  const file = inp.files[0];
  const zh = document.getElementById('zHole').value;
  const zl = document.getElementById('zLine').value;
  const exp = document.getElementById('expectedLabel').value;
  const sfps = document.getElementById('sampleFps').value;

  const isVideo = file.type.startsWith('video/') || /\.(mp4|avi|mov|mkv|webm|m4v)$/i.test(file.name);
  document.getElementById('uploadProgress').textContent = isVideo ? 'Uploading & scanning video frames...' : 'Analyzing image...';
  btn.disabled = true; btn.textContent = 'Inspecting...';

  try {
    const buf = await file.arrayBuffer();
    const endpoint = isVideo ? '/api/upload_video' : '/api/upload_image';
    const url = `${endpoint}?filename=${encodeURIComponent(file.name)}&z_hole=${zh}&z_line=${zl}&expected=${encodeURIComponent(exp)}&sample_fps=${sfps}${roiQueryParams()}`;
    const res = await fetch(url, { method: 'POST', body: buf });
    const d = await res.json();
    if (d.error) { alert(d.error); return; }
    renderInspect(d);
  } finally {
    btn.disabled = false; btn.textContent = 'Inspect';
    document.getElementById('uploadProgress').textContent = '';
  }
}

async function toggleLiveCamera() {
  const btn = document.getElementById('liveCamBtn');
  const wrap = document.getElementById('liveCamWrap');
  const video = document.getElementById('liveVideo');
  if (LIVE_STREAM) {
    clearInterval(LIVE_TIMER); LIVE_TIMER = null;
    LIVE_STREAM.getTracks().forEach(t => t.stop());
    LIVE_STREAM = null;
    wrap.style.display = 'none';
    btn.textContent = 'Start Live Camera';
    return;
  }
  try {
    LIVE_STREAM = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'environment' }, audio: false });
    video.srcObject = LIVE_STREAM;
    wrap.style.display = 'flex';
    btn.textContent = 'Stop Live Camera';
    const capCanvas = document.createElement('canvas');
    LIVE_TIMER = setInterval(async () => {
      if (LIVE_BUSY || video.videoWidth === 0) return;
      LIVE_BUSY = true;
      try {
        capCanvas.width = 640; capCanvas.height = 480;
        capCanvas.getContext('2d').drawImage(video, 0, 0, 640, 480);
        const blob = await new Promise(r => capCanvas.toBlob(r, 'image/jpeg', 0.85));
        const zh = document.getElementById('zHole').value;
        const zl = document.getElementById('zLine').value;
        const exp = document.getElementById('expectedLabel').value;
        const url = `/api/upload_image?filename=live_camera.jpg&z_hole=${zh}&z_line=${zl}&expected=${encodeURIComponent(exp)}${roiQueryParams()}`;
        const res = await fetch(url, { method: 'POST', body: await blob.arrayBuffer() });
        const d = await res.json();
        if (!d.error) renderInspect(d);
      } finally {
        LIVE_BUSY = false;
      }
    }, 800);
  } catch (err) {
    alert('Could not access camera: ' + err.message);
  }
}

async function saveCurrentAsGood() {
  const img = document.getElementById('imgOrig');
  if (!img.src || !img.src.startsWith('data:')) { alert('Inspect a fabric image/frame first.'); return; }
  const blob = await (await fetch(img.src)).blob();
  const res = await fetch(`/api/save_good?dummy=1${roiQueryParams()}`, { method: 'POST', body: await blob.arrayBuffer() });
  const d = await res.json();
  if (d.error) { alert(d.error); return; }
  alert(`Saved clean fabric sample! Total good images: ${d.count}`);
  await loadSummary();
  await loadSamples();
}

async function uploadGoodZip() {
  const inp = document.getElementById('zipInput');
  if (!inp.files.length) { alert('Choose good defect.zip first'); return; }
  const buf = await inp.files[0].arrayBuffer();
  const res = await fetch('/api/upload_good_zip', { method: 'POST', body: buf });
  const d = await res.json();
  if (d.error) { alert(d.error); return; }
  alert(`Extracted ${d.count} good images!`);
  await loadSummary();
  await loadSamples();
}

async function runBenchmark() {
  const btn = document.getElementById('benchBtn');
  btn.disabled = true; btn.textContent = 'Starting...';
  try {
    let d = await (await fetch('/api/benchmark')).json();
    while (d.status === 'running') {
      btn.textContent = d.stage || 'Running...';
      await new Promise(r => setTimeout(r, 1500));
      d = await (await fetch('/api/benchmark')).json();
    }
    if (d.error) { alert(d.error); return; }
    let html = '<table><thead><tr><th>Defect / Source</th><th>Method</th><th>Flagged</th><th>Good False Alarms</th><th>Accuracy</th><th>Image Quality</th><th>Verdict</th></tr></thead><tbody>';
    for (const r of d.rows) {
      const cls = (r.verdict.includes('Promising') || r.verdict.includes('Video')) ? 'ok' : (r.verdict.includes('Weak') || r.verdict.includes('Stricter') ? 'warn' : 'bad');
      html += `<tr><td>${r.defect}</td><td>${r.method}</td><td>${r.caught}</td><td>${r.false_alarm}</td><td><strong>${r.accuracy}</strong></td><td>${r.image_quality}</td><td><span class="pill ${cls}">${r.verdict}</span></td></tr>`;
    }
    html += '</tbody></table>';
    document.getElementById('benchResult').innerHTML = html;
  } finally {
    btn.disabled = false; btn.textContent = 'Run Benchmark on Local Data';
  }
}

(async () => {
  await loadSummary();
  await loadSamples();
  await inspectSelected();
})();
</script>
</body>
</html>
"""


class DefectHandler(BaseHTTPRequestHandler):
    def _send_json(self, obj: dict, status: int = 200) -> None:
        raw = json.dumps(obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        qs = parse_qs(parsed.query)
        try:
            if parsed.path == "/":
                body = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif parsed.path == "/api/summary":
                counts = {cat: len(_get_folder_files(cat)) for cat in FOLDER_ALIASES}
                counts["videos"] = len(_get_folder_files("videos"))
                self._send_json({"counts": counts})
            elif parsed.path == "/api/list":
                cat = qs.get("category", ["hole"])[0]
                files = [p.name for p in _get_folder_files(cat)]
                self._send_json({"files": files})
            elif parsed.path == "/api/inspect":
                cat = qs.get("category", ["hole"])[0]
                fname = qs.get("file", [""])[0]
                zh = float(qs.get("z_hole", ["6"])[0])
                zl = float(qs.get("z_line", ["4"])[0])
                expected = qs.get("expected", ["auto"])[0]
                sample_fps = float(qs.get("sample_fps", ["2"])[0])
                roi_box = _parse_roi_box(qs)
                use_ai_lock = qs.get("ai_lock", ["1"])[0] != "0"
                match = next((p for p in _get_folder_files(cat) if p.name == fname), None)
                if match is None:
                    self._send_json({"error": f"File not found: {fname}"}, 404)
                    return
                if cat == "videos":
                    self._send_json(_run_inspect_video(match, zh, zl, sample_fps, expected, roi_box, use_ai_lock))
                else:
                    self._send_json(_run_inspect_image(match, zh, zl, expected, roi_box, use_ai_lock))
            elif parsed.path == "/api/benchmark":
                self._send_json(_get_benchmark_status())
            else:
                self.send_error(404)
        except Exception as exc:
            self._send_json({"error": str(exc)}, 500)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        qs = parse_qs(parsed.query)
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length)
        try:
            if parsed.path in ("/api/upload_image", "/api/upload_video"):
                fname = qs.get("filename", ["upload.bin"])[0]
                zh = float(qs.get("z_hole", ["6"])[0])
                zl = float(qs.get("z_line", ["4"])[0])
                expected = qs.get("expected", ["auto"])[0]
                sample_fps = float(qs.get("sample_fps", ["2"])[0])
                roi_box = _parse_roi_box(qs)
                use_ai_lock = qs.get("ai_lock", ["1"])[0] != "0"
                default_ext = ".mp4" if parsed.path == "/api/upload_video" else ".jpg"
                suffix = Path(fname).suffix or default_ext
                with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
                    tmp.write(body)
                    tmp_path = Path(tmp.name)
                try:
                    if parsed.path == "/api/upload_video":
                        res = _run_inspect_video(tmp_path, zh, zl, sample_fps, expected, roi_box, use_ai_lock)
                    else:
                        res = _run_inspect_image(tmp_path, zh, zl, expected, roi_box, use_ai_lock)
                    res["filename"] = fname
                finally:
                    tmp_path.unlink(missing_ok=True)
                self._send_json(res)
            elif parsed.path == "/api/save_good":
                arr = np.frombuffer(body, dtype=np.uint8)
                bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if bgr is None:
                    self._send_json({"error": "Invalid image"}, 400)
                    return
                roi_box = _parse_roi_box(qs)
                use_ai_lock = qs.get("ai_lock", ["1"])[0] != "0"
                res = inspect_frame_with_dataset(bgr, roi_box=roi_box, use_ai_lock=use_ai_lock)
                fmask = res["fabric_mask"]
                ys, xs = np.where(fmask > 0)
                if len(xs) > 0:
                    bgr_640 = cv2.resize(bgr, (640, 480))
                    crop = bgr_640[int(ys.min()):int(ys.max()) + 1, int(xs.min()):int(xs.max()) + 1]
                else:
                    crop = bgr
                dest = DATA_DIR / "good"
                dest.mkdir(parents=True, exist_ok=True)
                out_p = dest / f"good_{int(time.time() * 1000)}.png"
                cv2.imwrite(str(out_p), crop)
                get_comparator().ensure_ready(force=True)
                self._send_json({"count": len(_get_folder_files("good"))})
            elif parsed.path == "/api/upload_good_zip":
                DATA_DIR.mkdir(parents=True, exist_ok=True)
                zpath = DATA_DIR / "good defect.zip"
                zpath.write_bytes(body)
                dest = DATA_DIR / "good"
                dest.mkdir(parents=True, exist_ok=True)
                with zipfile.ZipFile(zpath) as zf:
                    zf.extractall(dest)
                get_comparator().ensure_ready(force=True)
                self._send_json({"count": len(_get_folder_files("good"))})
            else:
                self.send_error(404)
        except Exception as exc:
            self._send_json({"error": str(exc)}, 500)

    def log_message(self, format: str, *args) -> None:
        return


def main() -> None:
    VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
    parser = argparse.ArgumentParser(description="Start Fabric Defect Detection web UI.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8501)
    args = parser.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), DefectHandler)
    threading.Thread(target=lambda: (get_comparator(), _get_benchmark_status()), daemon=True).start()
    print(f"Fabric Defect Detection web app running at http://{args.host}:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
