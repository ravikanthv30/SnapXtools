# SnapXtools — SnapSweep & SnapSort

Two standalone, **100% offline / local** photo organization tools powered by ONNX Runtime, EXIF metadata, and SQLite caching — no photos ever leave your device.

- **SnapSweep** — Finds duplicate, burst, and same-person/different-angle photos, ranks the best **Keeper** per group (resolution, portrait-safe face sharpness, centering, edge-crop, optional closed-eye check), flags blurry/cropped unique shots, and tracks live + cumulative storage savings.
- **SnapSort** — Organizes **Trips/Vacations**, **Local Outings**, and **Special Events** into folders (using offline reverse geocoding + competing neutral CLIP prompts), skipping casual daily home photos.

Both tools run completely independently — use either one alone or in any order.

---

## Quickstart

### 1. Install dependencies
```powershell
pip install -r requirements.txt
```

Optional extras:
- **HEIC/HEIF photos (iPhone/Android):** `pip install pillow-heif`
- **Offline city/state names for SnapSort:** `pip install reverse_geocoder`

### 2. Download local ONNX models (one-time, ~190 MB)
```powershell
python setup_models.py
```

Models downloaded to `models/`:
- `vision_model_quantized.onnx` & `text_model_quantized.onnx` + `tokenizer.json` (CLIP ViT-B/32 INT8)
- `face_detection_yunet_2023mar.onnx` (YuNet face detector + 5-point landmarks)
- `face_recognition_sface_2021dec.onnx` (SFace 128-d face embeddings)

After setup, scanning and sorting run **completely offline**.

---

## Usage

### SnapSweep (Duplicate, Burst & Blur Cleanup)
```powershell
# Launch live interactive UI directly (pick any folder with Browse... and click Scan Folder):
python run.py snapsweep-ui

# Or run headless CLI scan first (dry-run — no files touched):
python run.py snapsweep "C:\Path\To\Photos" --out output_snapsweep --eye-heuristic
python run.py snapsweep-ui --plan output_snapsweep\plan.json

# Optional CLI apply / undo:
python run.py apply --plan output_snapsweep\plan.json --mode review
python run.py apply --plan output_snapsweep\plan.json --mode trash
python run.py undo --manifest output_snapsweep\manifest.json
```

### SnapSort (Trip, Outing & Event Organizer)
```powershell
# Launch live interactive UI directly (defaults to DCIM on phones; pick any folder & click Sort Folder):
python run.py snapsort-ui

# Or run headless CLI first (auto-detects Home or pass --home "City"):
python run.py snapsort "C:\Path\To\Photos" --out output_snapsort --home "YourCity" --ui

# Reuse an existing SnapSweep cache for near-instant sorting:
python run.py snapsort "C:\Path\To\Photos" --out output_snapsort --cache output_snapsweep\cache.sqlite --ui
```

**SnapSort UI highlights:**
- Defaults to `DCIM/Camera` / `DCIM` on phones when available (or `Pictures` on desktop)
- Editable album folder names & per-album enable toggles
- Scalable **searchable bottom-sheet album picker** with pinned `Skip / Unassigned`, `+ New Album...`, recent strip, and **multi-select batch move**
- Safe **Copy to Albums/**, **Move to Albums/**, and **Undo Last Action**

---

## Configuration
All thresholds, ranking weights, home radius, trip gap/distance rules, offline metro aliases, landmarks, and CLIP event/neutral prompts live in [config.json](config.json).

## Tests
```powershell
python -m unittest discover -s tests -v
```

## Notes
- **Dry-run by default:** Scanning and sorting never modify photos until you explicitly apply an action.
- **Reversible actions:** Moves record a `manifest.json` / `albums_manifest.json` for undo. Recycle Bin actions use the OS trash (`Send2Trash`).
- **Privacy:** Local-only SQLite caching (`cache.sqlite`) stores little-endian `float32` embeddings (portable directly to a future Rust + `ort` + Slint desktop/Android app).

## License
MIT — see [LICENSE](LICENSE).
