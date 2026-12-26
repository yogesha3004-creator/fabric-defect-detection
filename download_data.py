"""Download available dataset folders from Google Drive and extract local zips.

Replaces Colab Block 1 / Block 10 / Block 17 with a resilient local downloader
that pulls each Drive subfolder independently and continues if a single file
hits Google Drive's gdown rate/permission limit.
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import urllib.request
import zipfile
import gdown

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

DRIVE_SUBFOLDERS = {
    "Broken stitch": "https://drive.google.com/drive/folders/192LaDV_o5UBWwRIuXRTuAli5bUEM3pEV",
    "hole": "https://drive.google.com/drive/folders/1on_F58grekeVl8ZxP9rrWkFAt5DehikE",
    "lines": "https://drive.google.com/drive/folders/1_T17bJLRmS5rhFW9Eqs16obafFZjPSwA",
    "stain": "https://drive.google.com/drive/folders/1rpL6yPvZPV7Ua7VweRUTFpmdOKeToOTa",
}

ZIP_TARGETS = {
    "good defect.zip": DATA_DIR / "good",
    "lines.zip": DATA_DIR / "lines_zip",
    "stain.zip": DATA_DIR / "stain_zip",
}


def _download_one(file_id: str, out_path: Path) -> tuple[bool, str]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists() and out_path.stat().st_size > 0:
        return True, "cached"
    url = f"https://drive.usercontent.google.com/download?id={file_id}&export=download&confirm=t"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            ctype = resp.headers.get("Content-Type", "")
            data = resp.read()
        if "text/html" not in ctype.lower() and len(data) > 0:
            out_path.write_bytes(data)
            return True, "ok"
    except Exception:
        pass
    # Fallback to gdown for edge cases
    try:
        res = gdown.download(id=file_id, output=str(out_path), quiet=True)
        if res and out_path.exists() and out_path.stat().st_size > 0:
            return True, "gdown"
    except Exception as exc:
        return False, str(exc)
    return False, "download failed"


def download_subfolders() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for name, url in DRIVE_SUBFOLDERS.items():
        target = DATA_DIR / name
        target.mkdir(parents=True, exist_ok=True)
        print(f"[LIST] {name} -> {target}", flush=True)
        try:
            files = gdown.download_folder(
                url=url,
                output=str(target),
                quiet=True,
                skip_download=True,
            )
            if not files:
                print(f"[WARN] No file list returned for {name}", flush=True)
                continue
            ok, failed = 0, 0
            with ThreadPoolExecutor(max_workers=4) as pool:
                futures = {
                    pool.submit(_download_one, f.id, Path(f.local_path)): Path(f.local_path).name
                    for f in files
                }
                for fut in as_completed(futures):
                    fname = futures[fut]
                    success, msg = fut.result()
                    if success:
                        ok += 1
                    else:
                        failed += 1
                        print(f"  [WARN] Failed {fname}: {msg}", flush=True)
            print(f"[DONE] {name}: {ok} ready, {failed} failed (out of {len(files)})", flush=True)
        except Exception as exc:
            print(f"[ERROR] Could not list/download {name}: {exc}", flush=True)


def extract_local_zips() -> None:
    for zip_name, dest in ZIP_TARGETS.items():
        zpath = DATA_DIR / zip_name
        if not zpath.exists():
            continue
        print(f"[UNZIP] {zpath.name} -> {dest}")
        try:
            dest.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(zpath) as zf:
                zf.extractall(dest)
            print(f"  [OK] Extracted {zpath.name}")
        except zipfile.BadZipFile:
            print(f"  [ERROR] {zpath.name} is corrupted (BadZipFile)")


def summarize() -> None:
    print("\n=== Local Dataset Summary ===")
    for folder in sorted(DATA_DIR.iterdir()):
        if not folder.is_dir():
            continue
        imgs = [
            p
            for p in folder.rglob("*")
            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        ]
        raw = [p for p in imgs if "processed" not in p.name.lower()]
        print(f"  {folder.name:<15} | total: {len(imgs):3d} | raw (non-processed): {len(raw):3d}")
    if not (DATA_DIR / "good").exists():
        print(
            "\n[NOTE] 'data/good' (from good defect.zip) is not present yet.\n"
            "       False-alarm checks on defect-free photos will be skipped until\n"
            "       you place 'good defect.zip' into 'data/' (or extract images into 'data/good/')."
        )


if __name__ == "__main__":
    download_subfolders()
    extract_local_zips()
    summarize()
