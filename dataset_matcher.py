"""Dataset-backed fabric & fault comparator using MobileNetV3-Small embeddings.

Compares incoming image/video fabric regions and candidate fault patches against
the local dataset (`data/hole`, `data/Broken stitch`, `data/lines`, `data/stain`,
and `data/good` when present) to:
  1. Exclude machine parts / non-fabric regions that do not resemble fabric.
  2. Verify candidate fault boxes against real fabric defect examples.
  3. Classify faults by comparing directly against the available dataset.
"""

from pathlib import Path
import pickle
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
import torch
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
CACHE_NPZ = DATA_DIR / "dataset_index.npz"
CACHE_PKL = DATA_DIR / "dataset_clf.pkl"

CLASS_FOLDERS: Dict[str, List[str]] = {
    "hole": ["hole"],
    "Broken stitch": ["Broken stitch"],
    "lines": ["lines_zip", "lines"],
    "stain": ["stain_zip", "stain"],
    "good": ["good"],
}

IMAGE_EXTS = {".jpg", ".jpeg", ".png"}
_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def _list_class_files() -> Dict[str, List[Path]]:
    found: Dict[str, List[Path]] = {}
    for cname, aliases in CLASS_FOLDERS.items():
        files: List[Path] = []
        for alias in aliases:
            folder = DATA_DIR / alias
            if not folder.exists():
                continue
            files = sorted(
                p
                for p in folder.rglob("*")
                if p.is_file()
                and p.suffix.lower() in IMAGE_EXTS
                and "processed" not in p.name.lower()
            )
            if files:
                break
        if files:
            found[cname] = files
    return found


class DatasetComparator:
    """Singleton MobileNetV3 + cosine-similarity + logistic-regression comparator."""

    def __init__(self) -> None:
        self.model = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT)
        self.model.eval()
        self.embeddings: Optional[np.ndarray] = None
        self.labels: Optional[np.ndarray] = None
        self.class_names: List[str] = []
        self.file_names: List[str] = []
        self.clf: Optional[LogisticRegression] = None
        self.cv_accuracy: Optional[float] = None
        self.signature: Optional[Tuple[Tuple[str, int], ...]] = None
        self.ensure_ready()

    def embed_bgr_batch(self, bgr_list: List[np.ndarray]) -> np.ndarray:
        if not bgr_list:
            return np.zeros((0, 576), dtype=np.float32)
        arrs = [
            cv2.cvtColor(cv2.resize(im, (224, 224)), cv2.COLOR_BGR2RGB)
            for im in bgr_list
        ]
        x = (
            torch.from_numpy(np.stack(arrs)).permute(0, 3, 1, 2).float() / 255.0
            - _MEAN
        ) / _STD
        with torch.no_grad():
            feat = self.model.avgpool(self.model.features(x)).flatten(1).numpy()
        norms = np.linalg.norm(feat, axis=1, keepdims=True) + 1e-8
        return (feat / norms).astype(np.float32)

    def ensure_ready(self, force: bool = False) -> None:
        class_files = _list_class_files()
        sig = tuple((k, len(v)) for k, v in sorted(class_files.items()))
        if not force and self.signature == sig and self.embeddings is not None:
            return

        if not force and CACHE_NPZ.exists() and CACHE_PKL.exists():
            try:
                npz = np.load(CACHE_NPZ, allow_pickle=False)
                with open(CACHE_PKL, "rb") as f:
                    meta = pickle.load(f)
                if tuple(meta.get("signature", ())) == sig:
                    self.embeddings = npz["embeddings"]
                    self.labels = npz["labels"]
                    self.class_names = meta["class_names"]
                    self.file_names = meta["file_names"]
                    self.clf = meta["clf"]
                    self.cv_accuracy = meta["cv_accuracy"]
                    self.signature = sig
                    return
            except Exception:
                pass

        if not class_files:
            self.embeddings = np.zeros((0, 576), dtype=np.float32)
            self.labels = np.zeros((0,), dtype=np.int64)
            self.class_names = []
            self.file_names = []
            self.clf = None
            self.cv_accuracy = None
            self.signature = sig
            return

        class_names = list(class_files.keys())
        X_parts: List[np.ndarray] = []
        y_parts: List[int] = []
        fnames: List[str] = []

        for ci, cname in enumerate(class_names):
            batch: List[np.ndarray] = []
            for p in class_files[cname]:
                im = cv2.imread(str(p))
                if im is None:
                    continue
                batch.append(im)
                fnames.append(f"{cname}/{p.name}")
                y_parts.append(ci)
                if len(batch) == 32:
                    X_parts.append(self.embed_bgr_batch(batch))
                    batch = []
            if batch:
                X_parts.append(self.embed_bgr_batch(batch))

        X = np.vstack(X_parts)
        y = np.array(y_parts, dtype=np.int64)

        clf = LogisticRegression(max_iter=1000, C=5.0)
        clf.fit(X, y)

        cv_acc: Optional[float] = None
        counts = np.bincount(y)
        if len(class_names) >= 2 and counts.min() >= 5:
            cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            scores = cross_val_score(LogisticRegression(max_iter=1000, C=5.0), X, y, cv=cv)
            cv_acc = round(float(scores.mean() * 100.0), 1)

        self.embeddings = X
        self.labels = y
        self.class_names = class_names
        self.file_names = fnames
        self.clf = clf
        self.cv_accuracy = cv_acc
        self.signature = sig

        DATA_DIR.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(CACHE_NPZ, embeddings=X, labels=y)
        with open(CACHE_PKL, "wb") as f:
            pickle.dump(
                {
                    "signature": sig,
                    "class_names": class_names,
                    "file_names": fnames,
                    "clf": clf,
                    "cv_accuracy": cv_acc,
                },
                f,
            )

    def ai_fabric_patch_mask(
        self,
        bgr_640: np.ndarray,
        sim_threshold: float = 0.54,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Score a 3x4 grid of 160x160 patches against the fabric dataset.

        Patches below `sim_threshold` (e.g. knitting machine frames, needles,
        screws, background tables) are masked out as non-fabric.
        """
        self.ensure_ready()
        h, w = bgr_640.shape[:2]
        if self.embeddings is None or len(self.embeddings) == 0:
            return np.full((h, w), 255, dtype=np.uint8), np.ones((3, 4), dtype=np.float32)

        patches: List[np.ndarray] = []
        coords: List[Tuple[int, int, int, int]] = []
        gh, gw = 3, 4
        ph, pw = h // gh, w // gw
        for r in range(gh):
            for c in range(gw):
                y0, y1 = r * ph, (r + 1) * ph if r < gh - 1 else h
                x0, x1 = c * pw, (c + 1) * pw if c < gw - 1 else w
                patches.append(bgr_640[y0:y1, x0:x1])
                coords.append((x0, y0, x1, y1))

        embs = self.embed_bgr_batch(patches)
        sims = (embs @ self.embeddings.T).max(axis=1)
        sim_grid = sims.reshape(gh, gw)

        mask = np.zeros((h, w), dtype=np.uint8)
        for idx, (x0, y0, x1, y1) in enumerate(coords):
            if sims[idx] >= sim_threshold:
                mask[y0:y1, x0:x1] = 255
        return mask, sim_grid

    def verify_candidate_boxes(
        self,
        bgr_640: np.ndarray,
        boxes: List[Tuple[int, int, int, int]],
        sim_threshold: float = 0.52,
    ) -> Tuple[List[Dict[str, object]], int]:
        """Verify each candidate defect box against dataset embeddings; reject machine artifacts."""
        self.ensure_ready()
        if not boxes or self.embeddings is None or len(self.embeddings) == 0:
            return [
                {"box": b, "label": "defect", "sim_pct": 0.0} for b in boxes
            ], 0

        h, w = bgr_640.shape[:2]
        crops: List[np.ndarray] = []
        for x, y, bw, bh in boxes:
            cx, cy = x + bw // 2, y + bh // 2
            half = max(48, bw, bh)
            x0, x1 = max(0, cx - half), min(w, cx + half)
            y0, y1 = max(0, cy - half), min(h, cy + half)
            crop = bgr_640[y0:y1, x0:x1]
            if crop.size == 0:
                crop = bgr_640
            crops.append(crop)

        embs = self.embed_bgr_batch(crops)
        sim_mat = embs @ self.embeddings.T
        best_idx = sim_mat.argmax(axis=1)
        best_sim = sim_mat.max(axis=1)
        probs = self.clf.predict_proba(embs) if self.clf is not None else None

        accepted: List[Dict[str, object]] = []
        rejected = 0
        for i, box in enumerate(boxes):
            sim = float(best_sim[i])
            if sim < sim_threshold:
                rejected += 1
                continue
            if probs is not None:
                ci = int(probs[i].argmax())
                lbl = self.class_names[ci]
                conf = float(probs[i][ci]) * 100.0
            else:
                lbl = self.class_names[int(self.labels[best_idx[i]])]
                conf = sim * 100.0
            accepted.append(
                {
                    "box": box,
                    "label": lbl,
                    "conf_pct": round(conf, 1),
                    "sim_pct": round(sim * 100.0, 1),
                }
            )
        return accepted, rejected

    def classify_fabric_roi(
        self,
        bgr_640: np.ndarray,
        fabric_mask: np.ndarray,
        sim_threshold: float = 0.54,
    ) -> Dict[str, object]:
        """Compare the segmented fabric-only ROI directly against the dataset."""
        self.ensure_ready()
        if self.embeddings is None or len(self.embeddings) == 0:
            return {
                "is_fabric": True,
                "dataset_sim_pct": 0.0,
                "pred_class": "unknown",
                "class_conf_pct": 0.0,
                "nearest_match": "-",
                "has_good_class": False,
                "cv_accuracy": None,
            }

        ys, xs = np.where(fabric_mask > 0)
        if len(xs) == 0 or (fabric_mask > 0).mean() < 0.04:
            return {
                "is_fabric": False,
                "dataset_sim_pct": 0.0,
                "pred_class": "No fabric detected",
                "class_conf_pct": 0.0,
                "nearest_match": "-",
                "has_good_class": "good" in self.class_names,
                "cv_accuracy": self.cv_accuracy,
            }

        x0, x1 = int(xs.min()), int(xs.max()) + 1
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        crop = bgr_640[y0:y1, x0:x1].copy()
        sub_mask = fabric_mask[y0:y1, x0:x1] > 0
        if not sub_mask.all():
            med_color = np.median(crop[sub_mask], axis=0).astype(np.uint8)
            crop[~sub_mask] = med_color

        emb = self.embed_bgr_batch([crop])[0]
        sims = emb @ self.embeddings.T
        best_i = int(sims.argmax())
        best_sim = float(sims[best_i])
        is_fabric = best_sim >= sim_threshold

        if self.clf is not None:
            probs = self.clf.predict_proba(emb[None, :])[0]
            ci = int(probs.argmax())
            pred_class = self.class_names[ci]
            conf = float(probs[ci]) * 100.0
        else:
            pred_class = self.class_names[int(self.labels[best_i])]
            conf = best_sim * 100.0

        return {
            "is_fabric": is_fabric,
            "dataset_sim_pct": round(best_sim * 100.0, 1),
            "pred_class": pred_class if is_fabric else "Non-fabric / Machine",
            "class_conf_pct": round(conf, 1),
            "nearest_match": f"{self.file_names[best_i]} ({round(best_sim * 100.0, 1)}%)",
            "has_good_class": "good" in self.class_names,
            "cv_accuracy": self.cv_accuracy,
        }


_COMPARATOR: Optional[DatasetComparator] = None


def get_comparator() -> DatasetComparator:
    global _COMPARATOR
    if _COMPARATOR is None:
        _COMPARATOR = DatasetComparator()
    return _COMPARATOR
