# Fabric Defect Detection (Local Laptop Edition)

Local Windows setup for the **Fabric Defect Detection Notebook (`Knit_new.ipynb`)** from the Tiruppur knitting plant R&D handover guide.

## What Is Included
- `download_data.py` — Downloads the 4 Google Drive subfolders (`Broken stitch`, `hole`, `lines`, `stain`) into `data/` without crashing the entire batch if one file hits a Drive permission/rate limit, and unzips any manually added zips (`good defect.zip`, `lines.zip`, `stain.zip`).
- `detectors.py` — Unified OpenCV toolbox containing all detectors from the notebook (`find_boxes`, `count_spots_fixed`, `streak_score`, `find_lines_v1`, `find_streaks_v4`, plus visualization helpers).
- `app.py` — Local web application (`http://127.0.0.1:8501`) to browse datasets, upload/inspect any fabric photo interactively with `z-limit` sliders, upload `good defect.zip`, and run the full notebook benchmark in your browser.
- `run_all.py` — CLI runner that executes the full evaluation across all available defect classes and saves visual output grids into `outputs/`. Also supports checking any single fabric photo with `--image`.
- `Knit_local.ipynb` — Local copy of `Knit_new.ipynb` with `/content/...` Colab paths replaced by local `./data/...` paths.

## Quick Start (PowerShell)
1. *(Optional, if not already installed)* Install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```
2. Download the Google Drive dataset (and extract any zips placed in `data/`):
   ```powershell
   python download_data.py
   ```
3. Run the full evaluation:
   ```powershell
   python run_all.py
   ```
   Check `outputs/` for the generated bounding-box and streak visualizations.
4. Test your own fabric photo or video (reports Accuracy & Image Quality in separate columns):
   ```powershell
   python run_all.py --image "C:\path\to\your\fabric_photo.jpg"
   python run_all.py --video "C:\path\to\your\fabric_video.mp4" --expected defect
   ```
   Or drop `.mp4`/`.avi`/`.mov` files into `data\videos\` and inspect them in the web app (`http://127.0.0.1:8501`).

## Adding Missing Defect-Free Photos (`good defect.zip`)
As noted in Section 3.1 of the handover manual, `good defect.zip` was uploaded manually in Colab and is not stored in the shared Google Drive folder. If you obtain `good defect.zip` from the previous author:
1. Copy `good defect.zip` into the `data\` folder.
2. Re-run `python download_data.py` (it will automatically unzip into `data\good\`).
3. Re-run `python run_all.py` to include false-alarm rates on defect-free fabric.
