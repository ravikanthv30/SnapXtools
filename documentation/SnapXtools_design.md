# SnapXtools — Detailed Design Document

> **Current Version:** v0.2 (Python + ONNX Runtime reference implementation)
> **Components:** **SnapSweep** (Duplicate, Burst & Blur Cleanup) · **SnapSort** (Trip, Outing & Event Organizer)

---

## 1. Purpose & Goals

**SnapXtools** is a **standalone, 100% offline/local** photo organization suite with **zero runtime dependency on** Czkawka or any cloud service. No photos, faces, or GPS coordinates ever leave the device.

It comprises two independent modules that can be run separately or in any order (optionally sharing a single SQLite feature cache):

1. **SnapSweep** — Targets real-world libraries containing:
   - Exact duplicates (`SHA-256`) and near-duplicate bursts
   - **Same person across different angles/poses** within a nearby timestamp/location
   - **Different people counts in similar scenes** grouped together while protecting at least one **Keeper** per distinct count (`Diff People Count` badge)
   - **Portrait-safe best-shot ranking** (full & eye-band Tenengrad face sharpness, bokeh protection, resolution, face size/clarity, centering, edge-crop, 5-point head pose, optional eye-open check)
   - **Multi-keeper selection** for medium/large bursts and quality-review flags for solo unique shots
   - **Safe, reversible actions** (dry-run by default; move non-keepers to `_CleanupFolder/` or OS Recycle Bin with `manifest.json` undo)
   - **Interactive browser UI** with 3-row stats dashboard, live progress bar, elapsed time, and cumulative saved-space tracking

2. **SnapSort** — Targets higher-level photo organization:
   - Separates **Trips/Vacations**, **Local Outings**, and **Large Home Events** while skipping casual everyday home photos
   - Offline place naming via `reverse_geocoder`, configurable `metro_aliases`, and local landmarks
   - Zero-shot CLIP event tagging guarded by **competing neutral prompts** to prevent false tags (e.g., casual indoor photos falsely labeled `Birthday`)
   - Interactive UI with count-only stats, mobile-friendly `DCIM` default path detection, editable folder names, and a scalable **searchable bottom-sheet album picker** with multi-select batch move

### Migration Strategy (Python v0.2 → Rust + Slint v2)
- **Current (Python v0.2):** Python + `onnxruntime` + NumPy/Pillow + SQLite + local interactive HTML/HTTP UIs. Fast to iterate on thresholds, ranking weights, and UX across thousands of real photos.
- **Target v2 (Windows + Android, matching Krokiet/Cedinia-style architecture):** Rust core + `ort` (DirectML / OpenVINO / NNAPI / QNN execution providers) + `rusqlite` + Slint UI.
- **Low-rework principles enforced today:**
  1. **No PyTorch / no OpenCV required** — pure `onnxruntime` + NumPy/Pillow for straightforward 1:1 Rust porting.
  2. **External `config.json`** — all thresholds, weights, prompts, metro aliases, landmarks, and preprocessing specs live outside code.
  3. **Binary-compatible SQLite schema** — embeddings stored as raw little-endian `float32` BLOBs so Rust can reuse the same cache directly.
  4. **Shared `manifest.json` / `albums_manifest.json`** formats for reversible move/copy/undo actions.
  5. **Modular package layout** — backend modules stay completely decoupled from UI servers.

---

## 2. High-Level Architecture

```mermaid
flowchart TD
    A["Input Folder"] --> B["Discover Images & Skip Tool Folders"]
    B --> C["SQLite Cache Lookup (path, size, mtime, model)"]
    C -->|Uncached| D["Decode Image, SHA-256 & EXIF (Date, GPS, FNumber, FocalLength)"]
    D --> E["Inference & Quality Pipeline (ONNX Runtime, spin=0)"]
    E --> E1["Scene Embedding (CLIP ViT-B/32 INT8)"]
    E --> E2["Face Detect + 5-pt Landmarks (YuNet + 2x2 High-Res Tile Rescue)"]
    E2 --> E3["5-pt Aligned Eye-Band Tenengrad Sharpness"]
    E2 --> E4["Face Identity Embedding (SFace 128-d)"]
    E2 --> E5["Optional Eye State (ONNX / conservative heuristic)"]
    E --> E6["Full-Image & Background Laplacian Sharpness"]
    E1 & E3 & E4 & E5 & E6 --> F["Write to SQLite Cache (float32 BLOBs)"]
    C -->|Cached| G["Load PhotoRecord & FaceRecord List"]
    F --> G

    G --> H["SnapSweep: 3-Tier Clustering (Union-Find + Anti-Chaining)"]
    H --> I["Ranking, Multi-Keeper & Diff People Count Protection"]
    I --> J["plan.json + Static report.html + snapsweep-ui"]
    J --> K["Safe Actions: _CleanupFolder/ | Recycle Bin | Undo"]

    G -.-> L["SnapSort (Standalone, Skips Face Detection When Cold)"]
    L --> M["Home Detection + Trip/Outing/Event Segmentation"]
    M --> N["Offline Geo + Landmarks + CLIP Event vs Neutral Prompts"]
    N --> O["albums_plan.json + snapsort-ui (Searchable Album Picker)"]
    O --> P["Safe Actions: Copy/Move to Albums/ | Undo"]
```

---

## 3. Repository Layout

```text
SnapXtools/
├── documentation/
│   └── SnapXtools_design.md        # This design document
├── README.md                       # Quickstart & usage guide
├── LICENSE                         # MIT license
├── requirements.txt                # Minimal Python dependencies
├── config.json                     # Tunable thresholds, weights, prompts, geo aliases
├── setup_models.py                 # One-time local ONNX downloader & verifier
├── run.py                          # CLI entry point
├── eval_expectations.py            # Optional evaluation helper
├── models/                         # Gitignored; populated by setup_models.py
├── snapxtools/
│   ├── __init__.py
│   ├── config.py                   # Typed dataclasses & JSON config loader
│   ├── cache.py                    # SQLite cache (float32 BLOBs + additive migrations)
│   ├── metadata.py                 # EXIF dates, GPS, FNumber, FocalLength, filename dates
│   ├── image_ops.py                # EXIF-oriented load, SHA-256, Laplacian/Tenengrad, 5-pt align, JPEG draft thumbs
│   ├── models.py                   # ORT sessions (spin=0), CLIP, YuNet (+2x2 tiles), SFace, eye slot, fallback
│   ├── clustering.py               # Exact SHA-256 + 3-tier EXIF/Time/GPS + Scene/Face Union-Find
│   ├── ranking.py                  # Portrait-safe scoring, 5-pt head pose, multi-keeper, diff-count protection
│   ├── albums.py                   # Home exclusion, Trips/Outings/Events, offline geo & competing CLIP tags
│   ├── safe_actions.py             # Dry-run apply/undo, _CleanupFolder/, Recycle Bin, manifest.json
│   ├── report.py                   # Static self-contained HTML report with embedded thumbnails
│   ├── ui_server.py                # SnapSweep interactive server (single-bind, live progress, 3-row stats)
│   ├── album_ui_server.py          # SnapSort interactive server (single-bind, searchable bottom-sheet picker)
│   ├── platform_utils.py           # OS helpers (default DCIM/Pictures dirs, folder browse dialog)
│   └── cli.py                      # Commands: snapsweep, snapsweep-ui, snapsort, snapsort-ui, apply, undo
└── tests/
    └── test_pipeline.py            # Automated unit test suite (11 tests)
```

---

## 4. Local ONNX Models, Session Tuning & Fallback

All models run **100% locally** after a one-time download via `python setup_models.py` (~190 MB total):

| Task | Model / File | Size (approx.) | Input | Output | License |
| --- | --- | --- | --- | --- | --- |
| **Scene embedding** | `vision_model_quantized.onnx` (CLIP ViT-B/32 INT8) | ~89 MB | `224x224` RGB center-crop, CLIP mean/std | `512-d` L2-normalized `float32` | MIT |
| **Album text labels** | `text_model_quantized.onnx` + `tokenizer.json` | ~67 MB | Tokenized prompt (`context_length=77`) | `512-d` L2-normalized `float32` | MIT |
| **Face detect + 5-pt landmarks** | `face_detection_yunet_2023mar.onnx` | ~232 KB | Fixed `640x640` BGR `[0,255]` letterboxed | Boxes, score, 5 landmarks (R/L eye, nose, R/L mouth) | MIT |
| **Face identity embedding** | `face_recognition_sface_2021dec.onnx` | ~39 MB | `112x112` 5-pt aligned BGR `[0,255]` | `128-d` L2-normalized `float32` | Apache 2.0 |
| **Eye open/closed (optional)** | `eye_state.onnx` (user-supplied slot) | ~1–5 MB | `32x32` grayscale eye crop | `[closed_prob, open_prob]` | — |

### High-Res DSLR Tile Rescue Pass
YuNet expects a fixed `[1, 3, 640, 640]` input tensor. To avoid missing small or distant faces on high-resolution photos (`max(w, h) >= 2400 px`):
- Runs full-frame YuNet first (`score_threshold = 0.48`, `nms_threshold = 0.35`).
- If `tile_high_res = true` and the full-frame pass found **no faces** or `max_face_area_ratio < 0.025`, runs a **2×2 overlapping tile pass** (`60%` width/height tiles) and merges all detections via NMS.
- For each kept face, aligns once to `112x112` and computes both the SFace embedding and the **aligned inner eye-band Tenengrad sharpness** (`crop(18, 32, 94, 70)`).

### ONNX Runtime Session Tuning
`_create_session()` configures every session with:
- `log_severity_level = 3` (ERROR only; suppresses harmless SFace initializer warnings)
- `inter_op_num_threads = 1`
- `graph_optimization_level = ORT_ENABLE_ALL`
- `session.intra_op.allow_spinning = "0"` and `session.inter_op.allow_spinning = "0"`

Disabling CPU busy-wait spinning prevents thread-synchronization overhead on Windows laptops and hybrid CPUs for small `batch=1` models, yielding **6.7×–7.6× faster** pure model inference (see Section 11).

### Fallback Mode & Execution Providers
- Configured provider preference: `["DmlExecutionProvider", "CPUExecutionProvider"]` (falls back gracefully to installed providers; CPU-only `onnxruntime` works out of the box).
- Running with `--allow-fallback` uses a deterministic pure-NumPy color/gradient descriptor when ONNX files are absent, while keeping EXIF, SHA-256 dedup, sharpness, clustering, reporting, and safe actions functional.

---

## 5. SQLite Cache Schema (Rust-Compatible)

All vectors are stored as raw **little-endian IEEE 754 `float32` BLOBs** (`dim * 4` bytes). Existing databases are safely upgraded via additive `ALTER TABLE` migrations on open.

```sql
CREATE TABLE IF NOT EXISTS photos (
    path            TEXT PRIMARY KEY,
    size            INTEGER NOT NULL,
    mtime           INTEGER NOT NULL,
    sha256          TEXT NOT NULL,
    width           INTEGER NOT NULL,
    height          INTEGER NOT NULL,
    capture_ts      REAL,
    ts_source       TEXT NOT NULL,      -- 'exif' | 'filename' | 'none'
    gps_lat         REAL,
    gps_lon         REAL,
    sharpness       REAL NOT NULL,      -- Full-image Laplacian variance
    f_number        REAL,               -- EXIF FNumber (0x829D) for bokeh detection
    focal_length    REAL,               -- EXIF FocalLength (0x920A)
    bg_sharpness    REAL,               -- Border/background sharpness outside faces
    scene_model     TEXT,
    scene_dim       INTEGER,
    scene_emb       BLOB,               -- float32[scene_dim]
    updated_at      REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS faces (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    photo_path      TEXT NOT NULL REFERENCES photos(path) ON DELETE CASCADE,
    face_index      INTEGER NOT NULL,
    det_score       REAL NOT NULL,
    x1 REAL, y1 REAL, x2 REAL, y2 REAL, -- Normalized [0..1]
    landmarks_json  TEXT,               -- 5-pt [[x,y], ...] normalized [0..1]
    sharpness       REAL NOT NULL,      -- Eye-band Tenengrad sharpness
    eyes_open_score REAL,               -- [0..1] or NULL if unknown/occluded
    eye_source      TEXT,               -- 'onnx' | 'heuristic' | 'occluded' | 'none'
    emb_model       TEXT,
    emb_dim         INTEGER,
    emb             BLOB                -- float32[emb_dim]
);

CREATE INDEX IF NOT EXISTS idx_faces_photo_path ON faces(photo_path);

CREATE TABLE IF NOT EXISTS text_embeddings (
    model           TEXT NOT NULL,
    label           TEXT NOT NULL,
    prompt          TEXT NOT NULL,
    dim             INTEGER NOT NULL,
    emb             BLOB NOT NULL,
    PRIMARY KEY (model, label)
);
```

Cache lookups check `(path, size, mtime)` and active model names. Tuning clustering thresholds, ranking weights, or album prompts **never** triggers re-inference (re-runs on cached folders complete in ~1–2 seconds).

---

## 6. Metadata Extraction & Confidence Tiers

1. **Timestamps (`ts_source`):**
   - `exif`: `DateTimeOriginal` → `DateTimeDigitized` → `DateTime` (plus `SubSecTimeOriginal` when present) — **high confidence**.
   - `filename`: Regex patterns (`IMG_YYYYMMDD_HHMMSS`, `PXL_...`, `YYYY-MM-DD_HH-MM-SS`, `Screenshot_...`) — **medium confidence**.
   - `none`: Unknown — **low confidence**. Filesystem `mtime` is intentionally **not** used as capture time.
2. **GPS:** Parses EXIF `GPSInfo` DMS tuples into signed decimal degrees; distances computed via Haversine formula (meters).
3. **Optics (for portrait bokeh awareness):** Parses EXIF `FNumber` (`0x829D`) and `FocalLength` (`0x920A`).

---

## 7. SnapSweep — Multi-Signal Clustering Algorithm

Union-Find connects photos within a sorted time window (`O(n · k)` for timestamped photos) plus an optional strict fallback for untimestamped photos.

### Guards Applied Before Matching
- **Exact duplicate shortcut:** Same `size` and `sha256` always merge (`tier = "exact"`, `scene_sim = 1.0`).
- **Orientation guard (`require_same_orientation = true`):** Landscape, portrait, and square shots stay separate.
- **Same-person guard (`require_face_match_when_both_have_faces = true`):** When both photos have detected faces, pairs with `best_face_sim < min_same_person_face_sim (0.58)` are blocked so different people taken at the same time/place keep at least one photo each.
- **Optional face-count guard (`require_same_face_count = false` by default):** Disabled so visually similar photos with different people counts stay grouped together for review (and are instead protected at ranking time via `keep_one_per_face_count = true`). Can be re-enabled in `config.json` for strict separation.

### 3-Tier Match Rules (ONNX Defaults)

| Tier | Metadata Available | Time / GPS Window | Burst (`<= 10s`) Thresholds | Non-Burst (`> 10s`) Thresholds |
| --- | --- | --- | --- | --- |
| **Tier 1** | Timestamp + GPS | `<= 5.0 min` & `<= 150 m` | `scene >= 0.87`, or (`face >= 0.72` & `scene >= 0.81`) | `scene >= 0.922`, or (`face >= 0.72` & `scene >= 0.925`) |
| **Tier 2** | Timestamp (GPS missing) | `<= 5.0 min` | `scene >= 0.89`, or (`face >= 0.72` & `scene >= 0.84`) | `scene >= 0.935`, or (`face >= 0.72` & `scene >= 0.84`) |
| **Tier 3** | Missing timestamp | Visual-only fallback | `scene >= 0.93`, or (`face >= 0.75` & `scene >= 0.86`) | Tagged `low_metadata_confidence = true` |

- **Crowd shot relaxation:** For pairs where both photos have `>= 5` valid faces (`det_score >= 0.55`) and `time_delta <= 60s`, the face-match scene floor relaxes to `0.85` (Tier 1 & Tier 2).

### Component-Level Anti-Chaining
Before merging two components `ri` and `rj`:
1. **Max group span (`max_group_span_seconds = 120.0`):** Rejects merges that would stretch a group's timestamp span beyond 2 minutes (prevents slow drift chains across a 5-minute window).
2. **Transitive face check:** Verifies all face-bearing members across `ri` and `rj` still satisfy `best_face_similarity >= min_same_person_face_sim`, preventing chaining like `PersonA — no_face — PersonB`.

---

## 8. SnapSweep — Best-Shot Ranking & Multi-Keeper Logic

Each photo in a group receives a normalized composite score in `[0, 1]` minus explicit penalties. Portrait-specific weights shift emphasis onto the face when the group contains faces:

| Component | No-Face Weight | With-Face Weight | Computation |
| --- | ---: | ---: | --- |
| **Full-image sharpness** | `0.25` | `0.10` | Laplacian variance normalized to group max |
| **Face sharpness** | `0.25` | `0.34` | **Log-scaled, capped at 3× group median** eye-band Tenengrad energy (stops single noisy outliers from crushing smooth skin) |
| **Resolution** | `0.12` | `0.12` | `log(pixels) / log(group_max_pixels)` |
| **Face size & clarity** | `0.14` | `0.14` | `0.6 * area_norm + 0.4 * det_score` |
| **Centering & framing** | `0.10` | `0.10` | `1 - normalized_dist_from_center` |
| **5-pt Head Pose** | `0.10` | `0.10` | Straight-on yaw (`0.55`) + level pitch (`0.45`) from YuNet landmarks |
| **Eyes open** | `0.10` | `0.10` | Average `eyes_open_score` across prominent faces (`area >= 40%` of primary face) |

### Portrait Bokeh Protection & Defect Badges
- **Portrait bokeh detection:** Enabled when `f_number <= 2.8` **or** `face_sharpness / bg_sharpness >= 1.6`. Protects intentional shallow depth-of-field portraits from false `"Blurry"` badges.
- **Explicit penalties & badges:**
  - `Eyes Closed` (ONNX eye score `< 0.35`): `-0.35` penalty
  - `Check Eyes` (heuristic eye score `< 0.35`): `-0.05` penalty (dark uniform eye crops such as sunglasses return `eye_source = "occluded"` instead of being flagged as closed)
  - `Edge-Cropped` (bbox within `1%` of border): `-0.18` penalty
  - `Head Down` (`pitch_ratio > 0.72` from 5-pt landmarks): `-0.16` penalty (also gates occluded-eye penalty so straight-on sunglasses are not penalized)
  - `Blurry Face`, `Blurry`, `Off-Center` (centroid dist `> 0.55`), `Lower Res` (`< 60%` of group max pixels), `No Face` (`-0.12` in face groups)

### Keeper Selection Rules
1. **Top-scoring photo** in every group is always marked `Keeper`.
2. **Protect each distinct people count (`keep_one_per_face_count = true`):**
   - Computes prominent face count (`det_score >= 0.55`, `area >= 0.25 * max_area`) per photo.
   - When a group contains `> 1` distinct count, tags every photo (`No Person`, `1 Person`, `N People`), promotes the highest-scoring photo for each distinct count to `Keeper`, and marks secondary-count keepers with `Diff People Count`.
3. **Multi-keeper for bursts (`multi_keeper_enabled = true`):**
   - For groups of `4–5` photos: up to **2** keepers. For `6+` photos: up to **3** keepers.
   - Additional photos qualify only if `score >= 0.80` and free of severe defect badges (`Blurry Face`, `Blurry`, `Eyes Closed`, `Edge-Cropped`, `Head Down`).
4. **Solo unique review flags:** Non-grouped photos are never auto-selected for removal, but blurry/cropped/head-down/check-eyes solo shots appear in a separate unchecked review section.

---

## 9. SnapSort — Standalone Trip, Outing & Event Organizer

SnapSort runs completely standalone (and skips face detection when indexing cold for speed), or reuses an existing SnapSweep `cache.sqlite`.

1. **Home Detection:**
   - Uses explicit `--home-lat`/`--home-lon`, offline `--home "City"` lookup via `reverse_geocoder`, or auto-detects Home by ranking location clusters on `(distinct_months, distinct_days, count)`.
   - Default home radius: `10.0 km`.
2. **3-Category Segmentation (skips everyday home photos):**
   - **Trips / Vacations:** Photos `>= 80 km` from Home, chained with max gap `48 h` and radius `100 km` (nearby no-GPS photos within `6 h` can attach).
   - **Local Outings:** Away-from-home-radius or landmark clusters (`gap <= 8 h`, `radius <= 15 km`, `>= 4` photos) — e.g., zoo, theme park, beach day.
   - **Home Events:** Dense gatherings near Home (`>= 10` photos) that strongly match a celebration/event prompt.
   - Remaining daily/casual photos are left in **Skipped / Unassigned**.
3. **Offline Place & Landmark Naming:**
   - Uses local `reverse_geocoder` (100% offline).
   - Merges neighborhoods into parent metros via `metro_aliases` (e.g., `Manhattan` / `Brooklyn` → `New_York`; `Paradise` / `Winchester` → `Las_Vegas`).
   - Supports configurable GPS `landmarks` (e.g., `SeaWorld`, `Balboa_Park`, `Disneyland`, `Statue_of_Liberty`).
4. **Competing Neutral CLIP Prompts (Zero-Shot Tagging):**
   - Event labels (`Birthday`, `Wedding`, `Graduation`, `Beach`, `Mountain_Hike`, `Concert`, `Pets`) must beat **neutral baseline prompts** (`everyday_home`, `casual_portrait`, `casual_outdoors`) by:
     - `score >= 0.25`, `margin >= 0.025`, and `photo_fraction >= 0.30`.

---

## 10. Interactive Web UIs & Safe Actions

Both UI servers bind strictly with `allow_reuse_address = False` (`_SingleBindHTTPServer`) so old processes cannot silently double-bind the same port on Windows.

### SnapSweep UI (`snapsweep-ui`, default port `8765`)
- Optional `--plan` (launch empty and pick any folder via `Browse...`).
- Background scan thread with `GET /api/progress` polling, live progress bar, current file, cache hit count, and formatted elapsed time (`took Xm Ys`).
- **3-Row Stats Dashboard:**
  1. *Library & Grouping:* **Processed** (total bytes bold, photo count & elapsed time subtitle), In Grouping, Excluded (Unique)
  2. *Pending Selection:* **Space You Can Save** (green bold), Selected Now
  3. *Already Saved:* **Memory Already Saved** (blue bold cumulative via `ui_history.json`), Moved / Recycled breakdown, Remaining on Disk
- **Safe Actions Only:**
  - `Move Selected to _CleanupFolder/` (default, undoable via `manifest.json`)
  - `Send Selected to Recycle Bin` (OS trash via `Send2Trash`)
  - `Undo Last Move` (restores files recorded in `manifest.json`)
- Clicking any card or checkbox toggles Keep / Selected (never modifies files until confirmed).

### SnapSort UI (`snapsort-ui`, default port `8766`)
- Optional `--plan`; defaults folder picker to `DCIM/Camera` / `DCIM` on mobile or `Pictures` on desktop.
- **Count-Only Stats** (no bytes): Processed, Suggested Albums, Photos in Albums, Skipped.
- Editable album folder names, enable/disable toggles, and a **scalable searchable bottom-sheet album picker** with pinned `Skip / Unassigned`, `+ New Album...`, recent strip, and **multi-select batch move**.
- Safe **Copy to Albums/**, **Move to Albums/**, and **Undo Last Action** (`albums_manifest.json`).

### Undoable Manifest Format
Every move/copy/trash records `{"action", "src", "dst", "sha256", "group_id" | "album_id"}` in `manifest.json` / `albums_manifest.json`. Undo restores moved/copied files safely (and notes that Recycle Bin items must be restored via OS trash).

---

## 11. Performance Profile & Optimizations

Measured on a representative 13-photo sample (12 MP phone shots through 149.8 MP high-res JPEG, 8 logical CPU cores, CPU-only ONNX Runtime):

### Pure Model Inference (`batch=1`, real random tensors)

| Model | Default (`spin=1`) | Optimized (`spin=0`, `ORT_ENABLE_ALL`) | Speedup |
| --- | ---: | ---: | ---: |
| CLIP Vision INT8 | `89.0 ms` | **`13.0 ms`** | **6.8×** |
| YuNet Face Det | `30.6 ms` | **`4.0 ms`** | **7.6×** |
| SFace Embed | `55.2 ms` | **`8.3 ms`** | **6.7×** |

### End-to-End Per-Photo Stage Breakdown (Before → After)

| Stage | Before (avg/photo) | After (avg/photo) | Optimization Applied |
| --- | ---: | ---: | --- |
| `load` (PIL decode + EXIF) | `0.280s` | `0.160s` | — |
| `yunet_tile` (2×2 tiles) | `0.268s` | `0.129s` | ORT `spin=0` + `ORT_ENABLE_ALL` |
| `sface_embed` | `0.156s` | **`0.018s`** | ORT `spin=0` + `ORT_ENABLE_ALL` (**8.7×**) |
| `clip` | `0.142s` | `0.076s` | ORT `spin=0` + `ORT_ENABLE_ALL` |
| `yunet_full` | `0.140s` | `0.063s` | ORT `spin=0` + `ORT_ENABLE_ALL` |
| `lap` + `bg` | `0.069s` | `0.062s` | Resize before `.convert("L")` |
| `sha` + `align_sharp` | `0.010s` | `0.008s` | — |
| **Total average** | **`1.066s`** | **`0.515s`** | **2.1× faster** (typical 12 MP: `0.13s–0.38s`) |

Additionally, `create_thumbnail_data_uri()` now calls JPEG `draft("RGB", (max_side * 2, max_side * 2))` before transposing to speed up static `report.html` generation.

### Future Speed Opportunities
1. Decode into a single working-resolution image (e.g. `max_side = 2560` + JPEG `draft()`) while preserving original `(width, height)` for ranking — avoids re-resizing 12–150 MP bitmaps inside CLIP, YuNet, tiles, and sharpness.
2. Skip the 2×2 tile pass when full-frame YuNet already detects `>= 2` high-confidence faces.
3. Prefetch/decode the next photo on a background loader thread overlapping with inference.
4. Skip SFace embedding on tiny background faces (`< 0.1%` image area).
5. Optional GPU acceleration via `onnxruntime-directml` on Windows (or DirectML/NNAPI/QNN in Rust v2).

---

## 12. CLI Command Reference

```powershell
# SnapSweep — interactive UI (folder picker + live progress + 3-row stats)
python run.py snapsweep-ui
python run.py snapsweep-ui --plan output_snapsweep\plan.json

# SnapSweep — headless scan (dry-run; writes plan.json, report.html, cache.sqlite)
python run.py snapsweep "<photos_folder>" --out output_snapsweep --eye-heuristic

# Safe CLI apply & undo
python run.py apply --plan output_snapsweep\plan.json --mode review   # -> _CleanupFolder/
python run.py apply --plan output_snapsweep\plan.json --mode trash    # -> Recycle Bin
python run.py undo --manifest output_snapsweep\manifest.json

# SnapSort — interactive UI (DCIM default + searchable album picker)
python run.py snapsort-ui
python run.py snapsort-ui --plan output_snapsort\albums_plan.json

# SnapSort — headless sort (optionally reusing SnapSweep's SQLite cache)
python run.py snapsort "<photos_folder>" --out output_snapsort --home "City" --ui
python run.py snapsort "<photos_folder>" --out output_snapsort --cache output_snapsweep\cache.sqlite --ui

# Automated tests
python -m unittest discover -s tests -v
```

*(Note: Legacy aliases `scan`, `ui`, `albums`, and `albums-ui` were removed in favor of the canonical `snapsweep*` / `snapsort*` commands.)*

---

## 13. Roadmap

### Phase 2 — Accuracy Upgrades (Optional ONNX Models)
- [ ] Dedicated eye-state / blink classifier (`eye_state.onnx`) to distinguish genuine blinks from squinting/sunglasses.
- [ ] Smile / open-mouth / expression scoring (e.g., MediaPipe Face Landmarker ONNX) to prefer natural smiles and everyone looking at the camera.
- [ ] Tighter face-identity matching & optional per-person clustering view.

### v2 — Rust + `ort` + Slint (Windows & Android)
- [ ] Replace `cache.py` with `rusqlite` reading the identical SQLite schema.
- [ ] Replace `models.py` with `ort` using DirectML/OpenVINO/QNN (Windows) and NNAPI/QNN (Android) with `allow_spinning = false`.
- [ ] Port `metadata.py`, `image_ops.py`, `clustering.py`, `ranking.py`, `albums.py`, and `safe_actions.py` using golden JSON fixtures from Python v0.2.
- [ ] Replace browser UIs with native Slint desktop and Android views.
