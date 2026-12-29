from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

from .albums import build_smart_album_plan
from .cache import PhotoCache, PhotoRecord
from .clustering import cluster_photos
from .config import AppConfig, load_config
from .image_ops import background_sharpness, compute_sha256, laplacian_variance, load_image_and_metadata
from .models import ModelBundle
from .ranking import flag_solo_photo, rank_group
from .report import generate_html_report
from .safe_actions import apply_plan, undo_manifest

log = logging.getLogger("snapxtools")


def _discover_images(input_dir: Path, extensions: set[str]) -> list[Path]:
    files: list[Path] = []
    for p in sorted(input_dir.rglob("*")):
        if not p.is_file():
            continue
        # Skip tool-managed cleanup/album directories inside the input folder
        parts_lower = {part.lower() for part in p.relative_to(input_dir).parts[:-1]}
        if "_cleanupfolder" in parts_lower or "_review" in parts_lower or "albums" in parts_lower:
            continue
        if p.suffix.lower() in extensions:
            files.append(p)
    return files


def _ensure_text_embeddings(
    cache: PhotoCache,
    bundle: ModelBundle,
    labels_map: dict[str, str],
    model_name: str,
) -> dict[str, list[float]]:
    if bundle.status.text_mode != "onnx" or not labels_map:
        return {}
    cached = cache.get_text_embeddings(model_name, labels_map.keys())
    out: dict[str, list[float]] = {}
    for label, prompt in labels_map.items():
        hit = cached.get(label)
        if hit is not None and hit[0] == prompt:
            out[label] = hit[1]
            continue
        vec = bundle.encode_text(prompt)
        if vec is not None:
            cache.upsert_text_embedding(model_name, label, prompt, vec)
            out[label] = vec
    return out


def _ensure_album_text_embeddings(
    cache: PhotoCache,
    bundle: ModelBundle,
    cfg: AppConfig,
) -> tuple[dict[str, list[float]], dict[str, list[float]]]:
    model_name = cfg.models.get("clip_text", {}).get("name", "clip-text")
    ev = _ensure_text_embeddings(cache, bundle, cfg.albums.labels, model_name)
    neu = _ensure_text_embeddings(cache, bundle, cfg.albums.neutral_labels, model_name)
    return ev, neu


def _cmd_scan(args: argparse.Namespace, progress_cb: Any | None = None) -> int:
    import time as _time

    t_start = _time.monotonic()

    def _emit(
        stage: str,
        current: int = 0,
        total: int = 0,
        current_file: str = "",
        cache_hits_n: int = 0,
        errors_n: int = 0,
        message: str = "",
    ) -> None:
        if progress_cb is not None:
            progress_cb(
                {
                    "stage": stage,
                    "current": current,
                    "total": total,
                    "current_file": current_file,
                    "cache_hits": cache_hits_n,
                    "errors": errors_n,
                    "elapsed_sec": round(_time.monotonic() - t_start, 1),
                    "message": message,
                }
            )

    cfg = load_config(args.config)
    if args.time_window is not None:
        cfg.clustering.time_window_minutes = args.time_window
    if args.gps_radius is not None:
        cfg.clustering.gps_radius_meters = args.gps_radius
    if args.eye_heuristic:
        cfg.models.setdefault("eye_state", {})["use_heuristic_when_missing"] = True
    if args.no_exif_fallback:
        cfg.clustering.enable_no_exif_fallback = False

    input_dir = Path(args.input_dir).resolve()
    if not input_dir.is_dir():
        print(f"Error: input directory does not exist: {input_dir}", file=sys.stderr)
        return 1

    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = Path(args.cache).resolve() if args.cache else out_dir / "cache.sqlite"

    _emit("loading_models", message="Loading local ONNX models...")
    bundle = ModelBundle(cfg, allow_fallback=args.allow_fallback)
    _emit("discovering", message="Discovering images...")
    files = _discover_images(input_dir, cfg.supported_extensions)
    total_files = len(files)
    print(f"Found {total_files} images in {input_dir}")
    print(
        f"Models — scene: {bundle.status.scene_mode} ({bundle.status.scene_model_name}), "
        f"face: {bundle.status.face_mode}, eye: {bundle.status.eye_mode}, "
        f"album tags: {bundle.status.text_mode}"
    )
    _emit("analyzing", 0, total_files, message=f"Found {total_files} image(s). Starting analysis...")

    records: list[PhotoRecord] = []
    cache_hits = 0
    errors = 0

    with PhotoCache(cache_path) as cache:
        for idx, path in enumerate(files, start=1):
            st = path.stat()
            size = int(st.st_size)
            mtime = int(st.st_mtime)
            path_str = str(path)

            cached = cache.get_photo(
                path_str,
                size,
                mtime,
                expected_scene_model=bundle.status.scene_model_name,
                expected_face_model=bundle.status.face_model_name if bundle.status.face_mode == "onnx" else None,
            )
            if cached is not None:
                records.append(cached)
                cache_hits += 1
                if idx == 1 or idx % 10 == 0 or idx == total_files:
                    _emit("analyzing", idx, total_files, path.name, cache_hits, errors, f"Cached: {path.name}")
                continue

            try:
                _emit("analyzing", idx - 1, total_files, path.name, cache_hits, errors, f"Analyzing {path.name}...")
                rgb, meta = load_image_and_metadata(path)
                sha256 = compute_sha256(path)
                sharp = laplacian_variance(rgb)
                scene_emb = bundle.encode_scene(rgb)
                faces = bundle.detect_and_embed_faces(rgb)
                bg_sharp = background_sharpness(rgb, faces) if faces else None

                rec = PhotoRecord(
                    path=path_str,
                    size=size,
                    mtime=mtime,
                    sha256=sha256,
                    width=rgb.width,
                    height=rgb.height,
                    capture_ts=meta.capture_ts,
                    ts_source=meta.ts_source,
                    gps_lat=meta.gps_lat,
                    gps_lon=meta.gps_lon,
                    sharpness=sharp,
                    f_number=meta.f_number,
                    focal_length=meta.focal_length,
                    bg_sharpness=bg_sharp,
                    scene_model=bundle.status.scene_model_name,
                    scene_emb=scene_emb,
                    faces=faces,
                )
                cache.upsert_photo(rec, commit=False)
                if idx % 20 == 0:
                    cache.conn.commit()
                records.append(rec)
                print(f"[{idx}/{total_files}] Analyzed {path.name} ({len(faces)} face(s), ts={meta.ts_source})")
                _emit("analyzing", idx, total_files, path.name, cache_hits, errors, f"Analyzed {path.name} ({len(faces)} face(s))")
            except Exception as exc:
                errors += 1
                log.warning("Skipping %s: %s", path, exc)
                _emit("analyzing", idx, total_files, path.name, cache_hits, errors, f"Skipped {path.name}")

        cache.conn.commit()

    print(f"Processed {len(records)} images ({cache_hits} from cache, {errors} skipped).")
    _emit("clustering", total_files, total_files, "", cache_hits, errors, "Grouping similar photos and ranking keepers...")

    groups = cluster_photos(
        records,
        cfg.clustering,
        use_fallback_scene=(bundle.status.scene_mode == "fallback"),
    )

    plan_groups: list[dict[str, Any]] = []
    grouped_paths: set[str] = set()
    review_candidates = 0
    for grp in groups:
        ranked = rank_group(grp.photos, cfg.ranking)
        items = []
        for rp in ranked:
            grouped_paths.add(rp.photo.path)
            if not rp.is_keeper:
                review_candidates += 1
            items.append(
                {
                    "path": rp.photo.path,
                    "size": rp.photo.size,
                    "width": rp.photo.width,
                    "height": rp.photo.height,
                    "sha256": rp.photo.sha256,
                    "capture_ts": rp.photo.capture_ts,
                    "ts_source": rp.photo.ts_source,
                    "gps_lat": rp.photo.gps_lat,
                    "gps_lon": rp.photo.gps_lon,
                    "score": rp.score,
                    "is_keeper": rp.is_keeper,
                    "review_label": "Keeper" if rp.is_keeper else "Duplicate",
                    "metrics": rp.metrics,
                    "badges": rp.badges,
                }
            )
        plan_groups.append(
            {
                "group_id": grp.group_id,
                "low_metadata_confidence": grp.low_metadata_confidence,
                "match_tiers": grp.match_tiers,
                "avg_scene_sim": grp.avg_scene_sim,
                "max_face_sim": grp.max_face_sim,
                "photos": items,
            }
        )

    flagged_unique: list[dict[str, Any]] = []
    for rec in records:
        if rec.path in grouped_paths:
            continue
        solo_badges = flag_solo_photo(rec, cfg.ranking)
        if solo_badges:
            flagged_unique.append(
                {
                    "path": rec.path,
                    "size": rec.size,
                    "width": rec.width,
                    "height": rec.height,
                    "sha256": rec.sha256,
                    "capture_ts": rec.capture_ts,
                    "ts_source": rec.ts_source,
                    "gps_lat": rec.gps_lat,
                    "gps_lon": rec.gps_lon,
                    "metrics": {
                        "sharpness_full": round(rec.sharpness, 1),
                        "face_count": len(rec.faces),
                    },
                    "badges": solo_badges,
                }
            )

    total_bytes = sum(r.size for r in records)
    grouped_bytes = sum(r.size for r in records if r.path in grouped_paths)
    potential_savings_bytes = sum(
        item["size"]
        for grp in plan_groups
        for item in grp["photos"]
        if not item.get("is_keeper")
    )
    excluded_count = len(records) - len(grouped_paths)

    elapsed_sec = round(_time.monotonic() - t_start, 1)

    plan = {
        "version": 1,
        "input_dir": str(input_dir),
        "cache_path": str(cache_path),
        "inference_status": {
            "scene_mode": bundle.status.scene_mode,
            "scene_model_name": bundle.status.scene_model_name,
            "face_mode": bundle.status.face_mode,
            "face_model_name": bundle.status.face_model_name,
            "eye_mode": bundle.status.eye_mode,
        },
        "summary": {
            "total_photos": len(records),
            "in_groups_count": len(grouped_paths),
            "excluded_count": excluded_count,
            "cache_hits": cache_hits,
            "errors": errors,
            "total_groups": len(plan_groups),
            "review_candidates": review_candidates,
            "flagged_unique": len(flagged_unique),
            "total_bytes": total_bytes,
            "grouped_bytes": grouped_bytes,
            "potential_savings_bytes": potential_savings_bytes,
            "elapsed_sec": elapsed_sec,
        },
        "groups": plan_groups,
        "flagged_unique": flagged_unique,
    }

    plan_path = out_dir / "plan.json"
    plan_path.write_text(json.dumps(plan, indent=2), encoding="utf-8")

    report_path = out_dir / "report.html"
    generate_html_report(plan, report_path, embed_thumbnails=not args.no_thumbnails)

    print(f"Found {len(plan_groups)} similar group(s) ({review_candidates} photo(s) flagged as Duplicate) in {elapsed_sec:.1f}s.")
    print(f"Dry-run plan:  {plan_path}")
    print(f"HTML report:   {report_path}")
    return 0


def _cmd_apply(args: argparse.Namespace) -> int:
    manifest_path = apply_plan(
        args.plan,
        mode=args.mode,
        manifest_path=args.manifest,
        dry_run=args.dry_run,
    )
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    action_label = "Would apply" if args.dry_run else "Applied"
    print(f"{action_label} {len(data['operations'])} operation(s) in mode '{args.mode}'.")
    print(f"Manifest saved: {manifest_path}")
    return 0


def _cmd_undo(args: argparse.Namespace) -> int:
    restored, skipped = undo_manifest(args.manifest, dry_run=args.dry_run)
    action_label = "Would restore" if args.dry_run else "Restored"
    print(f"{action_label} {restored} file(s); skipped {skipped} (missing or trash actions).")
    return 0


def _cmd_ui(args: argparse.Namespace) -> int:
    from .ui_server import serve_ui

    serve_ui(
        args.plan,
        host=args.host,
        port=args.port,
        manifest_path=args.manifest,
        open_browser=not args.no_browser,
    )
    return 0


def _cmd_albums(args: argparse.Namespace) -> int:
    import time as _time

    t_start = _time.monotonic()
    cfg = load_config(args.config)
    if args.home:
        cfg.albums.home_query = args.home
    if args.home_lat is not None and args.home_lon is not None:
        cfg.albums.home_lat = args.home_lat
        cfg.albums.home_lon = args.home_lon
    if args.home_radius_km is not None:
        cfg.albums.home_radius_km = args.home_radius_km
    if args.trip_gap_hours is not None:
        cfg.albums.trip_max_gap_hours = args.trip_gap_hours
    if args.trip_radius_km is not None:
        cfg.albums.trip_radius_km = args.trip_radius_km

    input_dir = Path(args.input_dir).resolve()
    if not input_dir.is_dir():
        print(f"Error: input directory does not exist: {input_dir}", file=sys.stderr)
        return 1

    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = Path(args.cache).resolve() if args.cache else out_dir / "cache.sqlite"
    album_out_dir = Path(args.album_out).resolve() if args.album_out else (input_dir / cfg.albums.folder_prefix)

    bundle = ModelBundle(cfg, allow_fallback=args.allow_fallback)
    files = _discover_images(input_dir, cfg.supported_extensions)
    print(f"Found {len(files)} images in {input_dir} (standalone album sorting)")

    records: list[PhotoRecord] = []
    cache_hits = 0
    errors = 0

    with PhotoCache(cache_path) as cache:
        for idx, path in enumerate(files, start=1):
            st = path.stat()
            size = int(st.st_size)
            mtime = int(st.st_mtime)
            path_str = str(path)

            cached = cache.get_photo(
                path_str, size, mtime, expected_scene_model=bundle.status.scene_model_name
            )
            if cached is not None:
                records.append(cached)
                cache_hits += 1
                continue

            try:
                rgb, meta = load_image_and_metadata(path)
                sha256 = compute_sha256(path)
                sharp = laplacian_variance(rgb)
                scene_emb = bundle.encode_scene(rgb)
                # Standalone album sorting skips face detection for speed!
                rec = PhotoRecord(
                    path=path_str,
                    size=size,
                    mtime=mtime,
                    sha256=sha256,
                    width=rgb.width,
                    height=rgb.height,
                    capture_ts=meta.capture_ts,
                    ts_source=meta.ts_source,
                    gps_lat=meta.gps_lat,
                    gps_lon=meta.gps_lon,
                    sharpness=sharp,
                    scene_model=bundle.status.scene_model_name,
                    scene_emb=scene_emb,
                    faces=[],
                )
                cache.upsert_photo(rec, commit=False)
                if idx % 20 == 0:
                    cache.conn.commit()
                records.append(rec)
                print(f"[{idx}/{len(files)}] Indexed {path.name} (ts={meta.ts_source})")
            except Exception as exc:
                errors += 1
                log.warning("Skipping %s: %s", path, exc)

        cache.conn.commit()
        event_embs, neutral_embs = _ensure_album_text_embeddings(cache, bundle, cfg)

    result = build_smart_album_plan(
        records,
        cfg.albums,
        event_text_embeddings=event_embs,
        neutral_text_embeddings=neutral_embs,
    )

    albums_payload = [
        {
            "album_id": alb.album_id,
            "folder_name": alb.folder_name,
            "album_kind": alb.album_kind,
            "date_label": alb.date_label,
            "date_range_label": alb.date_range_label,
            "place_label": alb.place_label,
            "event_tag": alb.event_tag,
            "event_score": alb.event_score,
            "event_margin": alb.event_margin,
            "enabled": True,
            "photos": [
                {
                    "path": p.path,
                    "size": p.size,
                    "width": p.width,
                    "height": p.height,
                    "capture_ts": p.capture_ts,
                    "ts_source": p.ts_source,
                    "gps_lat": p.gps_lat,
                    "gps_lon": p.gps_lon,
                }
                for p in alb.photos
            ],
        }
        for alb in result.albums
    ]

    elapsed_sec = round(_time.monotonic() - t_start, 1)
    plan = {
        "version": 1,
        "input_dir": str(input_dir),
        "album_output_dir": str(album_out_dir),
        "cache_path": str(cache_path),
        "home_info": result.home_info,
        "summary": {
            "total_photos": len(records),
            "cache_hits": cache_hits,
            "errors": errors,
            "total_albums": len(albums_payload),
            "photos_in_albums": sum(len(a["photos"]) for a in albums_payload),
            "skipped_photos": len(result.skipped_photos),
            "elapsed_sec": elapsed_sec,
        },
        "albums": albums_payload,
        "skipped_photos": result.skipped_photos,
    }
    plan_path = out_dir / "albums_plan.json"
    plan_path.write_text(json.dumps(plan, indent=2), encoding="utf-8")

    home_desc = result.home_info.get("label") or "none"
    print(f"Processed {len(records)} images ({cache_hits} from cache, {errors} skipped) in {elapsed_sec:.1f}s.")
    print(f"Home location: {home_desc} (source={result.home_info.get('source')}, radius={cfg.albums.home_radius_km} km)")
    print(f"Proposed {len(albums_payload)} album(s) | Skipped {len(result.skipped_photos)} home/casual/unassigned photo(s).")
    for a in albums_payload:
        tag = f" [{a['event_tag']}]" if a["event_tag"] else ""
        print(f"  - {a['folder_name']} ({a['album_kind']}, {a['date_range_label']}, {len(a['photos'])} photos){tag}")
    print(f"Album plan: {plan_path}")

    if args.ui:
        from .album_ui_server import serve_album_ui

        serve_album_ui(plan_path, port=args.port, open_browser=not args.no_browser)
    return 0


def _cmd_albums_ui(args: argparse.Namespace) -> int:
    from .album_ui_server import serve_album_ui

    serve_album_ui(
        args.plan,
        host=args.host,
        port=args.port,
        manifest_path=args.manifest,
        open_browser=not args.no_browser,
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="SnapXtools",
        description="SnapXtools — SnapSweep (duplicate/burst cleanup) & SnapSort (trip/event album organizer), 100% local.",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable debug logging")
    sub = parser.add_subparsers(dest="command", required=True)

    scan = sub.add_parser(
        "snapsweep",
        help="SnapSweep: scan a folder for duplicate, burst, and blurry photos",
    )
    scan.add_argument("input_dir", help="Folder containing photos")
    scan.add_argument("--out", default="output_snapsweep", help="Output folder for plan.json, report.html, cache.sqlite")
    scan.add_argument("--config", default=None, help="Path to custom config.json")
    scan.add_argument("--cache", default=None, help="Path to SQLite cache file")
    scan.add_argument("--time-window", type=float, default=None, help="Override time window (minutes)")
    scan.add_argument("--gps-radius", type=float, default=None, help="Override GPS radius (meters)")
    scan.add_argument(
        "--no-exif-fallback",
        action="store_true",
        help="Disable strict visual-only matching for photos missing timestamps",
    )
    scan.add_argument(
        "--allow-fallback",
        action="store_true",
        help="Run with pure-NumPy visual fallback if ONNX models are not downloaded yet",
    )
    scan.add_argument(
        "--eye-heuristic",
        action="store_true",
        help="Enable approximate eye-openness check when eye_state.onnx is absent",
    )
    scan.add_argument("--no-thumbnails", action="store_true", help="Skip embedding base64 thumbnails in report.html")
    scan.set_defaults(func=_cmd_scan)

    apply_p = sub.add_parser("apply", help="Safely apply a SnapSweep plan.json (review move or recycle bin)")
    apply_p.add_argument("--plan", required=True, help="Path to plan.json generated by snapsweep")
    apply_p.add_argument(
        "--mode",
        choices=["review", "trash"],
        default="review",
        help="Action mode (default: review)",
    )
    apply_p.add_argument("--manifest", default=None, help="Path for undo manifest.json")
    apply_p.add_argument("--dry-run", action="store_true", help="Simulate actions without moving files")
    apply_p.set_defaults(func=_cmd_apply)

    undo_p = sub.add_parser("undo", help="Undo move/copy operations recorded in manifest.json")
    undo_p.add_argument("--manifest", required=True, help="Path to manifest.json")
    undo_p.add_argument("--dry-run", action="store_true", help="Simulate undo without moving files")
    undo_p.set_defaults(func=_cmd_undo)

    ui_p = sub.add_parser(
        "snapsweep-ui",
        help="Launch SnapSweep interactive UI (3-row stats, folder picker, checkboxes & safe actions)",
    )
    ui_p.add_argument("--plan", default=None, help="Optional existing plan.json (omit to pick a folder in the UI)")
    ui_p.add_argument("--manifest", default=None, help="Path for undo manifest.json")
    ui_p.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1)")
    ui_p.add_argument("--port", type=int, default=8765, help="Port (default: 8765)")
    ui_p.add_argument("--no-browser", action="store_true", help="Do not auto-open browser tab")
    ui_p.set_defaults(func=_cmd_ui)

    alb_p = sub.add_parser(
        "snapsort",
        help="SnapSort: standalone trip, outing, and event album sorter (skips casual home photos)",
    )
    alb_p.add_argument("input_dir", help="Folder containing photos")
    alb_p.add_argument("--out", default="output_snapsort", help="Output folder for albums_plan.json")
    alb_p.add_argument("--album-out", default=None, help="Target root directory for organized albums")
    alb_p.add_argument("--config", default=None, help="Path to custom config.json")
    alb_p.add_argument("--cache", default=None, help="Reuse an existing SQLite cache file")
    alb_p.add_argument("--home", default=None, help="Home city name (e.g. 'San Diego' or 'Poway, California')")
    alb_p.add_argument("--home-lat", type=float, default=None, help="Explicit home latitude")
    alb_p.add_argument("--home-lon", type=float, default=None, help="Explicit home longitude")
    alb_p.add_argument("--home-radius-km", type=float, default=None, help="Home radius in km (default: 10)")
    alb_p.add_argument("--trip-gap-hours", type=float, default=None, help="Max gap within a trip (default: 48h)")
    alb_p.add_argument("--trip-radius-km", type=float, default=None, help="Max distance jump within a trip (default: 100 km)")
    alb_p.add_argument("--allow-fallback", action="store_true", help="Allow fallback mode if ONNX models missing")
    alb_p.add_argument("--ui", action="store_true", help="Immediately launch SnapSort interactive UI")
    alb_p.add_argument("--port", type=int, default=8766, help="UI port (default: 8766)")
    alb_p.add_argument("--no-browser", action="store_true", help="Do not auto-open browser tab")
    alb_p.set_defaults(func=_cmd_albums)

    alb_ui_p = sub.add_parser(
        "snapsort-ui",
        help="Launch SnapSort interactive UI (folder picker, searchable bottom-sheet album picker)",
    )
    alb_ui_p.add_argument("--plan", default=None, help="Optional existing albums_plan.json (omit to pick a folder in the UI)")
    alb_ui_p.add_argument("--manifest", default=None, help="Path for undo albums_manifest.json")
    alb_ui_p.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1)")
    alb_ui_p.add_argument("--port", type=int, default=8766, help="Port (default: 8766)")
    alb_ui_p.add_argument("--no-browser", action="store_true", help="Do not auto-open browser tab")
    alb_ui_p.set_defaults(func=_cmd_albums_ui)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s: %(message)s",
    )
    return int(args.func(args))
