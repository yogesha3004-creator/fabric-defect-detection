"""Shared computer-vision detectors, fabric ROI segmentation, quality metrics, and video analyzer.

Restricts defect detection and quality scoring strictly to the fabric region,
excluding surrounding machine frames, clamps, tables, and backgrounds.
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np

DEFAULT_SIZE = (640, 480)
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}


def list_raw_images(folder: Path) -> List[Path]:
    """Return sorted raw image paths under `folder`, skipping '*processed*' files."""
    if not folder.exists():
        return []
    files = [
        p
        for p in folder.rglob("*")
        if p.is_file()
        and p.suffix.lower() in IMAGE_EXTS
        and "processed" not in p.name.lower()
    ]
    return sorted(files)


def list_videos(folder: Path) -> List[Path]:
    """Return sorted video paths under `folder`."""
    if not folder.exists():
        return []
    return sorted(
        p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXTS
    )


def _read_bgr(path: Path) -> np.ndarray:
    img = cv2.imread(str(path))
    if img is None:
        raise ValueError(f"Could not read image: {path}")
    return img


def _bgr_to_resized_gray(
    bgr: np.ndarray, size: Tuple[int, int] = DEFAULT_SIZE
) -> np.ndarray:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, size)


def segment_fabric_mask(
    bgr: np.ndarray,
    margin: int = 14,
    size: Tuple[int, int] = DEFAULT_SIZE,
) -> Tuple[np.ndarray, np.ndarray, bool]:
    """Segment the fabric region from surrounding machine/table background.

    Computes the macro segmentation on a fast 160x120 proxy and scales back to
    `size` so video frames and large batches stay real-time.

    Returns (fabric_mask, safe_mask, was_segmented).
    """
    sw, sh = 160, 120
    resized = cv2.resize(bgr, (sw, sh))
    h, w = sh, sw
    scale_x = size[0] / sw
    smargin = max(2, int(round(margin / scale_x)))

    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    hist = cv2.calcHist([blur], [0], None, [256], [0, 256]).ravel()
    prob = hist / (hist.sum() + 1e-9)
    bins = np.arange(256, dtype=np.float64)
    total_mean = (prob * bins).sum()
    total_var = (prob * ((bins - total_mean) ** 2)).sum() + 1e-9
    t_otsu, th = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    w0 = prob[: int(t_otsu) + 1].sum()
    w1 = 1.0 - w0
    if w0 > 0.01 and w1 > 0.01:
        m0 = (prob[: int(t_otsu) + 1] * bins[: int(t_otsu) + 1]).sum() / w0
        m1 = (prob[int(t_otsu) + 1 :] * bins[int(t_otsu) + 1 :]).sum() / w1
        eta2 = (w0 * w1 * ((m0 - m1) ** 2)) / total_var
    else:
        m0 = m1 = total_mean
        eta2 = 0.0

    center = blur[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4]
    c_med = float(np.median(center))
    border_strips = (
        blur[:5, :].ravel(),
        blur[-5:, :].ravel(),
        blur[:, :5].ravel(),
        blur[:, -5:].ravel(),
    )
    max_border_diff = max(abs(c_med - float(np.median(s))) for s in border_strips)
    mode_gap = abs(m1 - m0)

    fabric_mask = np.full((h, w), 255, dtype=np.uint8)
    segmented = False

    if (eta2 >= 0.55 and mode_gap >= 35.0 and max_border_diff >= 20.0) or (
        eta2 >= 0.72 and mode_gap >= 40.0
    ):
        cand = th.copy() if abs(c_med - m1) < abs(c_med - m0) else (255 - th)
        cand = cv2.morphologyEx(cand, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        cnts, _ = cv2.findContours(cand, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if cnts:
            c = max(cnts, key=cv2.contourArea)
            if cv2.contourArea(c) > 0.12 * h * w:
                filled = np.zeros((h, w), dtype=np.uint8)
                cv2.drawContours(filled, [c], -1, 255, -1)
                fabric_mask = filled
                segmented = True

    # Exclude border-connected machine/background regions with strong chroma shift
    lab = cv2.cvtColor(cv2.GaussianBlur(resized, (3, 3), 0), cv2.COLOR_BGR2LAB).astype(
        np.float32
    )
    core_mask = np.zeros((h, w), dtype=np.uint8)
    core_mask[h // 3 : 2 * h // 3, w // 3 : 2 * w // 3] = 255
    core_mask = cv2.bitwise_and(core_mask, fabric_mask)
    if (core_mask > 0).sum() < 16:
        core_mask = fabric_mask
    med_lab = np.median(lab[core_mask > 0], axis=0)
    dc = np.sqrt((lab[:, :, 1] - med_lab[1]) ** 2 + (lab[:, :, 2] - med_lab[2]) ** 2)
    diff_bg = ((dc > 16.0) & (fabric_mask > 0)).astype(np.uint8) * 255
    diff_bg = cv2.morphologyEx(diff_bg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    if diff_bg.sum() > 0:
        n_comp, labels = cv2.connectedComponents(diff_bg)
        border_labels = set()
        border_labels.update(np.unique(labels[0, :]).tolist())
        border_labels.update(np.unique(labels[-1, :]).tolist())
        border_labels.update(np.unique(labels[:, 0]).tolist())
        border_labels.update(np.unique(labels[:, -1]).tolist())
        border_labels.discard(0)
        if border_labels:
            lut = np.zeros(n_comp, dtype=bool)
            lut[list(border_labels)] = True
            bg_mask = lut[labels]
            temp = fabric_mask.copy()
            temp[bg_mask] = 0
            cnts, _ = cv2.findContours(temp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if cnts:
                c = max(cnts, key=cv2.contourArea)
                if cv2.contourArea(c) > 0.12 * h * w:
                    filled = np.zeros((h, w), dtype=np.uint8)
                    cv2.drawContours(filled, [c], -1, 255, -1)
                    fabric_mask = filled
                    segmented = True

    if segmented:
        safe = cv2.erode(
            fabric_mask, np.ones((2 * smargin + 1, 2 * smargin + 1), np.uint8)
        )
    else:
        safe = np.zeros((h, w), dtype=np.uint8)
        safe[smargin:-smargin, smargin:-smargin] = 255

    if (safe > 0).sum() < 0.08 * h * w:
        safe = np.zeros((h, w), dtype=np.uint8)
        safe[8:-8, 8:-8] = 255
        fabric_mask = safe.copy()
        segmented = False

    fabric_full = cv2.resize(fabric_mask, size, interpolation=cv2.INTER_NEAREST)
    safe_full = cv2.resize(safe, size, interpolation=cv2.INTER_NEAREST)
    return fabric_full, safe_full, segmented


def assess_image_quality(
    bgr: np.ndarray,
    fabric_mask: Optional[np.ndarray] = None,
) -> Dict[str, object]:
    """Compute no-reference image quality metrics strictly on the fabric pixels."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    lap_map = cv2.Laplacian(gray, cv2.CV_64F)

    if fabric_mask is not None:
        native_mask = cv2.resize(
            fabric_mask, (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_NEAREST
        ) > 0
        if native_mask.sum() > 100:
            vals = gray[native_mask]
            sharpness = float(np.var(lap_map[native_mask]))
            brightness = float(vals.mean())
            contrast = float(vals.std())
        else:
            sharpness = float(lap_map.var())
            brightness = float(gray.mean())
            contrast = float(gray.std())
    else:
        sharpness = float(lap_map.var())
        brightness = float(gray.mean())
        contrast = float(gray.std())

    sharp_score = float(min(100.0, np.log1p(sharpness) / np.log1p(400.0) * 100.0))
    if 65.0 <= brightness <= 190.0:
        bright_score = 100.0
    elif brightness < 65.0:
        bright_score = max(0.0, (brightness / 65.0) * 100.0)
    else:
        bright_score = max(0.0, ((255.0 - brightness) / 65.0) * 100.0)
    contrast_score = float(min(100.0, (contrast / 35.0) * 100.0))

    score = round(0.45 * sharp_score + 0.30 * bright_score + 0.25 * contrast_score, 1)
    grade = "Good" if score >= 70.0 else "Fair" if score >= 45.0 else "Poor"

    notes: List[str] = []
    if sharpness < 10.0:
        notes.append("Soft/smooth")
    if brightness < 50.0:
        notes.append("Dark")
    elif brightness > 210.0:
        notes.append("Overexposed")
    if contrast < 10.0:
        notes.append("Low contrast")
    if not notes:
        notes.append("Clear")

    return {
        "score": score,
        "grade": grade,
        "sharpness": round(sharpness, 1),
        "brightness": round(brightness, 1),
        "contrast": round(contrast, 1),
        "notes": ", ".join(notes),
    }


def count_spots_fixed_from_bgr(
    bgr: np.ndarray,
    sensitivity: int = 12,
    min_area: int = 40,
    border: int = 20,
    size: Tuple[int, int] = DEFAULT_SIZE,
    seg: Optional[Tuple[np.ndarray, np.ndarray, bool]] = None,
) -> int:
    """Legacy fixed-threshold spot detector constrained to fabric ROI."""
    gray = _bgr_to_resized_gray(bgr, size)
    fabric_mask, safe_mask, _ = (
        seg if seg is not None else segment_fabric_mask(bgr, margin=border, size=size)
    )
    g_fill = gray.copy()
    g_fill[fabric_mask == 0] = np.median(gray[fabric_mask > 0])
    plain = cv2.GaussianBlur(g_fill, (0, 0), 25)
    diff = cv2.GaussianBlur(cv2.absdiff(g_fill, plain), (5, 5), 0)
    _, mask = cv2.threshold(diff, sensitivity, 255, cv2.THRESH_BINARY)
    mask = cv2.bitwise_and(mask, safe_mask)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return sum(1 for c in contours if cv2.contourArea(c) > min_area)


def count_spots_fixed(
    path: Path,
    sensitivity: int = 12,
    min_area: int = 40,
    border: int = 20,
    size: Tuple[int, int] = DEFAULT_SIZE,
) -> int:
    return count_spots_fixed_from_bgr(_read_bgr(path), sensitivity, min_area, border, size)


def _hole_z_map(
    bgr: np.ndarray,
    margin: int = 14,
    size: Tuple[int, int] = DEFAULT_SIZE,
    seg: Optional[Tuple[np.ndarray, np.ndarray, bool]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    gray = _bgr_to_resized_gray(bgr, size)
    fabric_mask, safe_mask, segmented = (
        seg if seg is not None else segment_fabric_mask(bgr, margin=margin, size=size)
    )

    g_fill = gray.copy()
    g_fill[fabric_mask == 0] = np.median(gray[fabric_mask > 0])
    g = g_fill.astype(np.float32)
    plain = cv2.GaussianBlur(g, (0, 0), 25)
    diff = cv2.GaussianBlur(g - plain, (5, 5), 0)

    vals = diff[safe_mask > 0]
    mid = np.median(vals)
    raw_mad = float(np.median(np.abs(vals - mid)))
    noise = 1.0 if raw_mad < 0.05 else max(raw_mad * 1.4826, 0.5)
    z = np.abs(diff - mid) / noise
    return gray, safe_mask, z, segmented


def _boxes_from_z_map(
    z: np.ndarray,
    safe_mask: np.ndarray,
    z_limit: float,
    min_area: int = 40,
    max_area: int = 5000,
) -> List[Tuple[int, int, int, int]]:
    mask = (((z > z_limit) & (safe_mask > 0)).astype(np.uint8)) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes: List[Tuple[int, int, int, int]] = []
    for c in contours:
        area = cv2.contourArea(c)
        if min_area < area < max_area:
            x, y, w, h = cv2.boundingRect(c)
            boxes.append((x, y, w, h))
    return boxes


def find_boxes_from_bgr(
    bgr: np.ndarray,
    z_limit: float = 6.0,
    crop: int = 14,
    min_area: int = 40,
    max_area: int = 5000,
    size: Tuple[int, int] = DEFAULT_SIZE,
    seg: Optional[Tuple[np.ndarray, np.ndarray, bool]] = None,
) -> Tuple[np.ndarray, List[Tuple[int, int, int, int]], np.ndarray]:
    """Per-frame MAD z-score spot detector restricted strictly to the fabric ROI."""
    gray, safe_mask, z, _ = _hole_z_map(bgr, margin=crop, size=size, seg=seg)
    boxes = _boxes_from_z_map(
        z, safe_mask, z_limit=z_limit, min_area=min_area, max_area=max_area
    )
    return gray, boxes, safe_mask


def find_boxes_multi(
    bgr: np.ndarray,
    z_limits: Tuple[float, ...],
    crop: int = 14,
    min_area: int = 40,
    max_area: int = 5000,
    size: Tuple[int, int] = DEFAULT_SIZE,
    seg: Optional[Tuple[np.ndarray, np.ndarray, bool]] = None,
) -> Dict[float, int]:
    """Return box counts for multiple z-limits from a single image pass."""
    _, safe_mask, z, _ = _hole_z_map(bgr, margin=crop, size=size, seg=seg)
    return {
        zl: len(
            _boxes_from_z_map(
                z, safe_mask, z_limit=zl, min_area=min_area, max_area=max_area
            )
        )
        for zl in z_limits
    }


def find_boxes(
    path: Path,
    z_limit: float = 6.0,
    crop: int = 14,
    min_area: int = 40,
    max_area: int = 5000,
    size: Tuple[int, int] = DEFAULT_SIZE,
) -> Tuple[np.ndarray, List[Tuple[int, int, int, int]]]:
    gray, boxes, _ = find_boxes_from_bgr(
        _read_bgr(path), z_limit, crop, min_area, max_area, size
    )
    return gray, boxes


def draw_boxes(
    gray: np.ndarray,
    boxes: List[Tuple[int, int, int, int]],
    safe_mask: Optional[np.ndarray] = None,
    labels: Optional[List[str]] = None,
) -> np.ndarray:
    """Contrast-stretch fabric interior, dim excluded machine area, and draw boxes (RGB)."""
    if safe_mask is not None and (safe_mask > 0).sum() > 0:
        inner = gray[safe_mask > 0]
        lo, hi = np.percentile(inner, 1), np.percentile(inner, 99)
        bright = np.clip(
            (gray.astype(np.float32) - lo) / (hi - lo + 1e-6) * 255, 0, 255
        ).astype(np.uint8)
        bright[safe_mask == 0] = (bright[safe_mask == 0] * 0.25).astype(np.uint8)
        out = cv2.cvtColor(bright, cv2.COLOR_GRAY2BGR)
        sc, _ = cv2.findContours(safe_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, sc, -1, (0, 200, 0), 2)
    else:
        bright = (
            (gray * 0.25).astype(np.uint8)
            if safe_mask is not None
            else cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
        )
        out = cv2.cvtColor(bright, cv2.COLOR_GRAY2BGR)

    for idx, (x, y, w, h) in enumerate(boxes):
        cv2.rectangle(out, (x - 6, y - 6), (x + w + 6, y + h + 6), (0, 0, 255), 2)
        if labels and idx < len(labels) and labels[idx]:
            cv2.putText(
                out,
                labels[idx],
                (max(2, x - 4), max(14, y - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 255, 255),
                1,
                cv2.LINE_AA,
            )
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)


def streak_score_from_bgr(
    bgr: np.ndarray,
    crop: int = 16,
    size: Tuple[int, int] = DEFAULT_SIZE,
    seg: Optional[Tuple[np.ndarray, np.ndarray, bool]] = None,
) -> float:
    """1D row/column brightness z-score restricted strictly to fabric pixels."""
    gray = _bgr_to_resized_gray(bgr, size).astype(np.float32)
    _, safe_mask, _ = (
        seg if seg is not None else segment_fabric_mask(bgr, margin=crop, size=size)
    )
    mask_bool = safe_mask > 0
    g_masked = np.where(mask_bool, gray, 0.0)

    best = 0.0
    for axis in (0, 1):
        counts = mask_bool.sum(axis=axis)
        valid = counts > 0
        if valid.sum() < 30:
            continue
        prof = (g_masked.sum(axis=axis)[valid] / counts[valid]).astype(np.float32)
        smooth = cv2.GaussianBlur(prof.reshape(1, -1), (0, 0), 15).flatten()
        d = prof - smooth
        mid = np.median(d)
        noise = np.median(np.abs(d - mid)) * 1.4826 + 1e-6
        z = float(np.max(np.abs(d - mid)) / noise)
        best = max(best, z)
    return best


def streak_score(
    path: Path,
    crop: int = 16,
    size: Tuple[int, int] = DEFAULT_SIZE,
) -> float:
    return streak_score_from_bgr(_read_bgr(path), crop, size)


def find_lines_v1_from_bgr(
    bgr: np.ndarray,
    z_limit: float = 6.0,
    margin: int = 20,
    size: Tuple[int, int] = DEFAULT_SIZE,
    seg: Optional[Tuple[np.ndarray, np.ndarray, bool]] = None,
) -> Tuple[np.ndarray, Optional[Tuple[int, int, int, int]], List[Tuple[int, int]]]:
    """Column-profile line detector inside segmented fabric bounding box."""
    gray = _bgr_to_resized_gray(bgr, size)
    _, safe_mask, _ = (
        seg if seg is not None else segment_fabric_mask(bgr, margin=margin, size=size)
    )
    ys, xs = np.where(safe_mask > 0)
    if len(xs) == 0:
        return gray, None, []
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    if x1 - x0 < 50 or y1 - y0 < 50:
        return gray, None, []

    sub_mask = safe_mask[y0:y1, x0:x1] > 0
    sub_gray = np.where(sub_mask, gray[y0:y1, x0:x1].astype(np.float32), 0.0)
    counts = sub_mask.sum(axis=0)
    valid = counts > 0
    if not valid.any():
        return gray, None, []
    profile = np.zeros(x1 - x0, dtype=np.float32)
    profile[valid] = sub_gray.sum(axis=0)[valid] / counts[valid]
    if not valid.all():
        profile[~valid] = float(np.median(profile[valid]))
    smooth = cv2.GaussianBlur(profile.reshape(1, -1), (0, 0), 12).flatten()
    d = profile - smooth
    mid = np.median(d)
    noise = np.median(np.abs(d - mid)) * 1.4826 + 1e-6
    z = np.abs(d - mid) / noise

    cols = np.where(z > z_limit)[0]
    lines: List[List[int]] = []
    for col in cols:
        if not lines or int(col) - lines[-1][1] > 3:
            lines.append([int(col), int(col)])
        else:
            lines[-1][1] = int(col)
    return gray, (x0, y0, x1, y1), [(a + x0, b + x0) for a, b in lines]


def find_lines_v1(
    path: Path,
    z_limit: float = 6.0,
    margin: int = 20,
    size: Tuple[int, int] = DEFAULT_SIZE,
) -> Tuple[np.ndarray, Optional[Tuple[int, int, int, int]], List[Tuple[int, int]]]:
    return find_lines_v1_from_bgr(_read_bgr(path), z_limit, margin, size)


def _make_line_kernels(line_len: int = 21, step_deg: int = 10) -> List[np.ndarray]:
    ks: List[np.ndarray] = []
    c = line_len // 2
    for angle in range(0, 180, step_deg):
        k = np.zeros((line_len, line_len), np.float32)
        dx = np.cos(np.deg2rad(angle)) * c
        dy = np.sin(np.deg2rad(angle)) * c
        cv2.line(
            k,
            (int(round(c - dx)), int(round(c - dy))),
            (int(round(c + dx)), int(round(c + dy))),
            1,
            1,
        )
        ks.append(k / k.sum())
    return ks


_LINE_KERNELS = _make_line_kernels()


def _streaks_v4_z_map(
    bgr: np.ndarray,
    margin: int = 12,
    size: Tuple[int, int] = DEFAULT_SIZE,
    seg: Optional[Tuple[np.ndarray, np.ndarray, bool]] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    gray = _bgr_to_resized_gray(bgr, size)
    fabric_mask, safe, _ = (
        seg if seg is not None else segment_fabric_mask(bgr, margin=margin, size=size)
    )
    if safe.sum() == 0:
        return gray, None, None

    g2 = gray.copy()
    g2[fabric_mask == 0] = np.median(gray[fabric_mask > 0])
    bg = cv2.medianBlur(g2, 31)
    flat = g2.astype(np.float32) - bg.astype(np.float32)

    best = np.zeros_like(flat)
    best_abs = np.zeros_like(flat)
    for k in _LINE_KERNELS:
        r = cv2.filter2D(flat, -1, k)
        ra = np.abs(r)
        better = ra > best_abs
        best[better] = r[better]
        best_abs[better] = ra[better]

    vals = best[safe > 0]
    mid = np.median(vals)
    noise = np.median(np.abs(vals - mid)) * 1.4826 + 1e-6
    z = np.abs((best - mid) / noise)
    return gray, safe, z


def _streaks_from_z_map(
    safe: np.ndarray,
    z: np.ndarray,
    z_limit: float,
    min_len: int = 25,
    min_ratio: float = 3.0,
) -> List[Tuple[str, int, int, int, int]]:
    strong = ((z > z_limit) & (safe > 0)).astype(np.uint8)
    weak = ((z > 0.6 * z_limit) & (safe > 0)).astype(np.uint8)
    n_comp, lab = cv2.connectedComponents(weak, connectivity=8)
    keep = np.unique(lab[strong > 0])
    lut = np.zeros(n_comp, dtype=np.uint8)
    lut[keep[keep > 0]] = 255
    mask = lut[lab]

    mv = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 1), np.uint8))
    mh = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((1, 9), np.uint8))
    mask = cv2.dilate(cv2.bitwise_or(mv, mh), np.ones((3, 3), np.uint8))

    found: List[Tuple[str, int, int, int, int]] = []
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cc in cnts:
        (_, _), (rw, rh), _ = cv2.minAreaRect(cc)
        length = max(rw, rh)
        thick = max(min(rw, rh), 1.0)
        if length >= min_len and length / thick >= min_ratio:
            bx, by, bw, bh = cv2.boundingRect(cc)
            kind = "V" if bh >= 1.5 * bw else "H" if bw >= 1.5 * bh else "D"
            found.append((kind, bx, by, bw, bh))
    return found


def find_streaks_v4_from_bgr(
    bgr: np.ndarray,
    z_limit: float = 4.0,
    margin: int = 12,
    min_len: int = 25,
    min_ratio: float = 3.0,
    size: Tuple[int, int] = DEFAULT_SIZE,
    seg: Optional[Tuple[np.ndarray, np.ndarray, bool]] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray], List[Tuple[str, int, int, int, int]]]:
    """Multi-angle line-kernel + hysteresis streak detector restricted to fabric ROI."""
    gray, safe, z = _streaks_v4_z_map(bgr, margin=margin, size=size, seg=seg)
    if safe is None or z is None or (safe > 0).sum() == 0:
        return gray, safe, []
    return gray, safe, _streaks_from_z_map(
        safe, z, z_limit=z_limit, min_len=min_len, min_ratio=min_ratio
    )


def find_streaks_v4_multi(
    bgr: np.ndarray,
    z_limits: Tuple[float, ...],
    margin: int = 12,
    min_len: int = 25,
    min_ratio: float = 3.0,
    size: Tuple[int, int] = DEFAULT_SIZE,
    seg: Optional[Tuple[np.ndarray, np.ndarray, bool]] = None,
) -> Dict[float, int]:
    """Return streak counts for multiple z-limits from a single image pass."""
    _, safe, z = _streaks_v4_z_map(bgr, margin=margin, size=size, seg=seg)
    if safe is None or z is None:
        return {zl: 0 for zl in z_limits}
    return {
        zl: len(
            _streaks_from_z_map(
                safe, z, z_limit=zl, min_len=min_len, min_ratio=min_ratio
            )
        )
        for zl in z_limits
    }


def find_streaks_v4(
    path: Path,
    z_limit: float = 4.0,
    margin: int = 12,
    min_len: int = 25,
    min_ratio: float = 3.0,
    size: Tuple[int, int] = DEFAULT_SIZE,
) -> Tuple[np.ndarray, Optional[np.ndarray], List[Tuple[str, int, int, int, int]]]:
    return find_streaks_v4_from_bgr(_read_bgr(path), z_limit, margin, min_len, min_ratio, size)


def draw_streaks(
    gray: np.ndarray,
    safe: Optional[np.ndarray],
    found: List[Tuple[str, int, int, int, int]],
) -> np.ndarray:
    """Percentile-brighten fabric interior, dim excluded machine area, and draw streaks (RGB)."""
    if safe is not None and safe.sum() > 0:
        inner = gray[safe > 0]
        lo, hi = np.percentile(inner, 1), np.percentile(inner, 99)
    else:
        lo, hi = 0, 255
    bright = np.clip(
        (gray.astype(np.float32) - lo) / (hi - lo + 1e-6) * 255, 0, 255
    ).astype(np.uint8)
    if safe is not None:
        bright[safe == 0] = (bright[safe == 0] * 0.30).astype(np.uint8)
    out = cv2.cvtColor(bright, cv2.COLOR_GRAY2BGR)
    if safe is not None:
        sc, _ = cv2.findContours(safe, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, sc, -1, (0, 200, 0), 1)
    for kind, bx, by, bw, bh in found:
        color = (0, 0, 255) if kind == "V" else (255, 0, 0) if kind == "H" else (0, 220, 220)
        cv2.rectangle(out, (bx - 4, by - 4), (bx + bw + 4, by + bh + 4), color, 2)
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)


def _build_strict_fabric_mask(
    bgr_640: np.ndarray,
    roi_box: Optional[Tuple[float, float, float, float]] = None,
    use_ai_lock: bool = True,
    margin: int = 14,
) -> Tuple[np.ndarray, np.ndarray, bool]:
    """Combine optional manual ROI, AI dataset patch mask, and pixel segmentation."""
    from dataset_matcher import get_comparator

    h, w = bgr_640.shape[:2]
    if roi_box is not None:
        rx, ry, rw, rh = roi_box
        x0 = max(0, min(w - 1, int(round(rx * w))))
        y0 = max(0, min(h - 1, int(round(ry * h))))
        x1 = max(x0 + 16, min(w, int(round((rx + rw) * w))))
        y1 = max(y0 + 16, min(h, int(round((ry + rh) * h))))
        manual = np.zeros((h, w), dtype=np.uint8)
        manual[y0:y1, x0:x1] = 255
        pix_f, _, _ = segment_fabric_mask(bgr_640[y0:y1, x0:x1], margin=margin, size=(x1 - x0, y1 - y0))
        fabric_mask = np.zeros((h, w), dtype=np.uint8)
        fabric_mask[y0:y1, x0:x1] = pix_f
        safe_mask = cv2.erode(fabric_mask, np.ones((2 * margin + 1, 2 * margin + 1), np.uint8))
        if (safe_mask > 0).sum() < 100:
            safe_mask = cv2.erode(manual, np.ones((9, 9), np.uint8))
            fabric_mask = manual
        return fabric_mask, safe_mask, True

    pix_fabric, pix_safe, pix_seg = segment_fabric_mask(bgr_640, margin=margin, size=(w, h))
    if not use_ai_lock:
        return pix_fabric, pix_safe, pix_seg

    comp = get_comparator()
    ai_mask, _ = comp.ai_fabric_patch_mask(bgr_640, sim_threshold=0.54)
    if (ai_mask > 0).mean() < 0.04:
        empty = np.zeros((h, w), dtype=np.uint8)
        return empty, empty, True

    combined = cv2.bitwise_and(pix_fabric, ai_mask)
    if (combined > 0).mean() < 0.04:
        combined = ai_mask

    cnts, _ = cv2.findContours(combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        empty = np.zeros((h, w), dtype=np.uint8)
        return empty, empty, True

    c = max(cnts, key=cv2.contourArea)
    filled = np.zeros((h, w), dtype=np.uint8)
    cv2.drawContours(filled, [c], -1, 255, -1)
    safe_mask = cv2.erode(filled, np.ones((2 * margin + 1, 2 * margin + 1), np.uint8))
    if (safe_mask > 0).mean() < 0.03:
        safe_mask = filled.copy()
    return filled, safe_mask, True


def inspect_frame_with_dataset(
    bgr: np.ndarray,
    z_hole: float = 6.0,
    z_line: float = 4.0,
    roi_box: Optional[Tuple[float, float, float, float]] = None,
    use_ai_lock: bool = True,
) -> Dict[str, object]:
    """Analyze a single BGR frame strictly inside fabric, verified against dataset."""
    from dataset_matcher import get_comparator

    bgr_640 = cv2.resize(bgr, DEFAULT_SIZE)
    fabric_mask, safe_mask, segmented = _build_strict_fabric_mask(
        bgr_640, roi_box=roi_box, use_ai_lock=use_ai_lock, margin=14
    )
    comp = get_comparator()
    roi_info = comp.classify_fabric_roi(bgr_640, fabric_mask, sim_threshold=0.54)
    qual = assess_image_quality(bgr, fabric_mask=fabric_mask if (fabric_mask > 0).sum() > 0 else None)

    gray = cv2.cvtColor(bgr_640, cv2.COLOR_BGR2GRAY)
    if (safe_mask > 0).sum() == 0 or not roi_info["is_fabric"]:
        return {
            "is_fabric": False,
            "fabric_area_pct": 0.0,
            "hole_boxes": [],
            "hole_labels": [],
            "line_streaks": [],
            "rejected_machine_boxes": 0,
            "broken_stitch_z": 0.0,
            "flagged": False,
            "dataset_match": roi_info,
            "quality": qual,
            "orig_rgb": cv2.cvtColor(bgr_640, cv2.COLOR_BGR2RGB),
            "hole_rgb": draw_boxes(gray, [], safe_mask=safe_mask),
            "line_rgb": draw_streaks(gray, safe_mask, []),
            "fabric_mask": fabric_mask,
        }

    seg = (fabric_mask, safe_mask, segmented)
    gray_h, cand_boxes, _ = find_boxes_from_bgr(bgr_640, z_limit=z_hole, seg=seg)
    gray_l, _, cand_streaks = find_streaks_v4_from_bgr(bgr_640, z_limit=z_line, seg=seg)
    bs_z = streak_score_from_bgr(bgr_640, seg=seg)

    v_holes, rej_h = comp.verify_candidate_boxes(bgr_640, cand_boxes, sim_threshold=0.52)
    streak_rects = [(bx, by, bw, bh) for _, bx, by, bw, bh in cand_streaks]
    v_streaks_meta, rej_l = comp.verify_candidate_boxes(bgr_640, streak_rects, sim_threshold=0.52)
    accepted_rects = {tuple(m["box"]) for m in v_streaks_meta}
    verified_streaks = [s for s in cand_streaks if (s[1], s[2], s[3], s[4]) in accepted_rects]

    hole_boxes = [tuple(m["box"]) for m in v_holes]
    hole_labels = [f"{m['label']} {round(m['sim_pct'])}%" for m in v_holes]

    # When data/good is present, classifier directly tells good vs fault; otherwise require localized anomalies
    if roi_info["has_good_class"]:
        flagged = (roi_info["pred_class"] != "good") or len(hole_boxes) > 0 or len(verified_streaks) > 0
    else:
        flagged = len(hole_boxes) > 0 or len(verified_streaks) > 0

    return {
        "is_fabric": True,
        "fabric_area_pct": round(float((safe_mask > 0).mean()) * 100.0, 1),
        "hole_boxes": hole_boxes,
        "hole_labels": hole_labels,
        "line_streaks": verified_streaks,
        "rejected_machine_boxes": rej_h + rej_l,
        "broken_stitch_z": round(bs_z, 2),
        "flagged": flagged,
        "dataset_match": roi_info,
        "quality": qual,
        "orig_rgb": cv2.cvtColor(bgr_640, cv2.COLOR_BGR2RGB),
        "hole_rgb": draw_boxes(gray_h, hole_boxes, safe_mask=safe_mask, labels=hole_labels),
        "line_rgb": draw_streaks(gray_l, safe_mask, verified_streaks),
        "fabric_mask": fabric_mask,
    }


def _match_expected_label(
    expected_label: str,
    hole_boxes: int,
    line_streaks: int,
    bs_z: float,
    dataset_pred: str = "",
    flagged: bool = False,
) -> Optional[bool]:
    """Return whether a frame's prediction matches `expected_label`, or None if unlabeled."""
    any_defect = flagged or hole_boxes > 0 or line_streaks > 0
    if expected_label == "hole":
        return hole_boxes > 0 or dataset_pred == "hole"
    if expected_label == "lines":
        return line_streaks > 0 or dataset_pred == "lines"
    if expected_label == "broken_stitch":
        return bs_z > 4.0 or dataset_pred == "Broken stitch"
    if expected_label == "stain":
        return hole_boxes > 0 or dataset_pred == "stain"
    if expected_label == "defect":
        return any_defect
    if expected_label == "good":
        return not any_defect
    return None


def analyze_video(
    video_path: Path,
    z_hole: float = 6.0,
    z_line: float = 4.0,
    sample_fps: float = 2.0,
    max_frames: int = 90,
    expected_label: str = "auto",
    roi_box: Optional[Tuple[float, float, float, float]] = None,
    use_ai_lock: bool = True,
) -> Dict[str, object]:
    """Sample frames from a video and analyze only fabric regions matched to the dataset."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")

    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if fps <= 0.0:
            fps = 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

        step = max(1, int(round(fps / max(0.25, sample_fps))))
        if total_frames > 0 and (total_frames / step) > max_frames:
            step = max(1, int(np.ceil(total_frames / max_frames)))

        frame_records: List[Dict[str, object]] = []
        best_defect_score = -1
        preview_frame: Optional[Dict[str, object]] = None
        first_frame: Optional[Dict[str, object]] = None

        frame_idx = 0
        while len(frame_records) < max_frames:
            ok, bgr = cap.read()
            if not ok:
                break
            if frame_idx % step == 0:
                if width == 0 or height == 0:
                    height, width = bgr.shape[:2]
                res_f = inspect_frame_with_dataset(
                    bgr,
                    z_hole=z_hole,
                    z_line=z_line,
                    roi_box=roi_box,
                    use_ai_lock=use_ai_lock,
                )
                dm = res_f["dataset_match"]
                nh = len(res_f["hole_boxes"])
                nl = len(res_f["line_streaks"])
                bs_z = res_f["broken_stitch_z"]
                matched = _match_expected_label(
                    expected_label,
                    nh,
                    nl,
                    bs_z,
                    dataset_pred=str(dm["pred_class"]) if res_f["flagged"] else "",
                    flagged=res_f["flagged"],
                )

                rec = {
                    "frame_idx": frame_idx,
                    "time_sec": round(frame_idx / fps, 2),
                    "is_fabric": res_f["is_fabric"],
                    "fabric_area_pct": res_f["fabric_area_pct"],
                    "hole_boxes": nh,
                    "line_streaks": nl,
                    "rejected_machine": res_f["rejected_machine_boxes"],
                    "broken_stitch_z": bs_z,
                    "flagged": res_f["flagged"],
                    "dataset_pred": dm["pred_class"],
                    "dataset_sim_pct": dm["dataset_sim_pct"],
                    "matched_expected": matched,
                    "quality": res_f["quality"],
                }
                frame_records.append(rec)

                severity = nh * 2 + nl * 2 + (1 if res_f["flagged"] else 0)
                snap = {
                    "frame_idx": frame_idx,
                    "time_sec": rec["time_sec"],
                    "orig_rgb": res_f["orig_rgb"],
                    "hole_rgb": res_f["hole_rgb"],
                    "line_rgb": res_f["line_rgb"],
                    "hole_boxes": nh,
                    "line_streaks": nl,
                }
                if first_frame is None:
                    first_frame = snap
                if severity > best_defect_score:
                    best_defect_score = severity
                    preview_frame = snap
            frame_idx += 1
    finally:
        cap.release()

    if not frame_records:
        raise ValueError(f"Video contained no readable frames: {video_path}")

    n = len(frame_records)
    hole_flagged = sum(1 for r in frame_records if r["hole_boxes"] > 0)
    line_flagged = sum(1 for r in frame_records if r["line_streaks"] > 0)
    any_flagged = sum(1 for r in frame_records if r["flagged"])
    fabric_frames = sum(1 for r in frame_records if r["is_fabric"])
    total_rejected = sum(int(r["rejected_machine"]) for r in frame_records)

    avg_q = round(float(np.mean([r["quality"]["score"] for r in frame_records])), 1)
    avg_sharp = round(float(np.mean([r["quality"]["sharpness"] for r in frame_records])), 1)
    avg_bright = round(float(np.mean([r["quality"]["brightness"] for r in frame_records])), 1)
    avg_contrast = round(float(np.mean([r["quality"]["contrast"] for r in frame_records])), 1)
    q_grade = "Good" if avg_q >= 70.0 else "Fair" if avg_q >= 45.0 else "Poor"

    fabric_sims = [r["dataset_sim_pct"] for r in frame_records if r["is_fabric"]]
    avg_sim = round(float(np.mean(fabric_sims)), 1) if fabric_sims else 0.0
    fabric_preds = [r["dataset_pred"] for r in frame_records if r["is_fabric"]]
    top_pred = max(set(fabric_preds), key=fabric_preds.count) if fabric_preds else "Non-fabric / Machine"

    if expected_label == "auto":
        maj = max(any_flagged, n - any_flagged)
        accuracy_pct = None
        consistency_pct = round(100.0 * maj / n, 1)
    else:
        correct = sum(1 for r in frame_records if r["matched_expected"])
        accuracy_pct = round(100.0 * correct / n, 1)
        consistency_pct = accuracy_pct

    duration_s = round((total_frames / fps) if total_frames > 0 else (frame_idx / fps), 2)
    chosen_preview = preview_frame if preview_frame is not None else first_frame

    return {
        "filename": video_path.name,
        "resolution": f"{width}x{height}",
        "fps": round(fps, 2),
        "duration_s": duration_s,
        "sampled_frames": n,
        "fabric_frames": fabric_frames,
        "rejected_machine_boxes": total_rejected,
        "expected_label": expected_label,
        "accuracy_pct": accuracy_pct,
        "consistency_pct": consistency_pct,
        "hole_flagged_frames": hole_flagged,
        "line_flagged_frames": line_flagged,
        "any_defect_frames": any_flagged,
        "dataset_match": {
            "pred_class": top_pred,
            "dataset_sim_pct": avg_sim,
        },
        "quality": {
            "score": avg_q,
            "grade": q_grade,
            "sharpness": avg_sharp,
            "brightness": avg_bright,
            "contrast": avg_contrast,
        },
        "frames": frame_records,
        "preview": chosen_preview,
    }
