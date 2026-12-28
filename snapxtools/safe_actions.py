from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import Any


def _unique_destination(dest: Path) -> Path:
    if not dest.exists():
        return dest
    stem = dest.stem
    suffix = dest.suffix
    parent = dest.parent
    counter = 1
    while True:
        candidate = parent / f"{stem}_{counter}{suffix}"
        if not candidate.exists():
            return candidate
        counter += 1


def apply_plan(
    plan_path: Path | str,
    mode: str = "review",
    manifest_path: Path | str | None = None,
    dry_run: bool = False,
) -> Path:
    """Apply a dry-run plan.json safely and write a reversible manifest.json."""
    plan_file = Path(plan_path)
    with plan_file.open("r", encoding="utf-8") as fh:
        plan = json.load(fh)

    input_dir = Path(plan["input_dir"])
    out_manifest = Path(manifest_path) if manifest_path else plan_file.parent / "manifest.json"
    operations: list[dict[str, Any]] = []

    if mode in ("review", "trash"):
        for group in plan.get("groups", []):
            gid = group["group_id"]
            for item in group.get("photos", []):
                if item.get("is_keeper"):
                    continue
                src = Path(item["path"])
                if not src.exists():
                    continue
                if mode == "review":
                    dst = _unique_destination(input_dir / "_CleanupFolder" / gid / src.name)
                    if not dry_run:
                        dst.parent.mkdir(parents=True, exist_ok=True)
                        shutil.move(str(src), str(dst))
                    operations.append(
                        {
                            "action": "move",
                            "src": str(src),
                            "dst": str(dst),
                            "sha256": item.get("sha256"),
                            "group_id": gid,
                        }
                    )
                else:
                    if not dry_run:
                        from send2trash import send2trash  # type: ignore[import-not-found]

                        send2trash(str(src))
                    operations.append(
                        {
                            "action": "trash",
                            "src": str(src),
                            "dst": None,
                            "sha256": item.get("sha256"),
                            "group_id": gid,
                        }
                    )
    elif mode in ("album-move", "album-copy"):
        album_root = Path(plan.get("album_output_dir") or (input_dir / "Albums"))
        for album in plan.get("albums", []):
            folder = album["folder_name"]
            for src_str in album.get("photos", []):
                src = Path(src_str)
                if not src.exists():
                    continue
                dst = _unique_destination(album_root / folder / src.name)
                if mode == "album-move":
                    if not dry_run:
                        dst.parent.mkdir(parents=True, exist_ok=True)
                        shutil.move(str(src), str(dst))
                    action = "move"
                else:
                    if not dry_run:
                        dst.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(str(src), str(dst))
                    action = "copy"
                operations.append(
                    {
                        "action": action,
                        "src": str(src),
                        "dst": str(dst),
                        "album_id": album["album_id"],
                    }
                )
    else:
        raise ValueError(f"Unsupported mode: {mode}. Use review, trash, album-move, or album-copy.")

    manifest = {
        "version": 1,
        "mode": mode,
        "dry_run": dry_run,
        "created_at": time.time(),
        "plan_path": str(plan_file.resolve()),
        "operations": operations,
    }
    out_manifest.parent.mkdir(parents=True, exist_ok=True)
    with out_manifest.open("w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    return out_manifest


def apply_selected_paths(
    plan_path: Path | str,
    selected_paths: list[str],
    mode: str = "review",
    manifest_path: Path | str | None = None,
    dry_run: bool = False,
) -> tuple[Path, int, int]:
    """Safely move or trash an explicit user-selected subset of paths from plan.json.

    Returns (manifest_path, applied_count, skipped_count).
    """
    if mode not in ("review", "trash"):
        raise ValueError(f"Unsupported mode: {mode}. Use 'review' or 'trash'.")

    plan_file = Path(plan_path)
    with plan_file.open("r", encoding="utf-8") as fh:
        plan = json.load(fh)

    input_dir = Path(plan["input_dir"])
    out_manifest = Path(manifest_path) if manifest_path else plan_file.parent / "manifest.json"

    # Restrict strictly to paths present in the plan (prevents touching unrelated files)
    allowed: dict[str, tuple[str, str | None]] = {}
    for group in plan.get("groups", []):
        gid = group["group_id"]
        for item in group.get("photos", []):
            allowed[str(Path(item["path"]).resolve())] = (gid, item.get("sha256"))
    for item in plan.get("flagged_unique", []):
        allowed[str(Path(item["path"]).resolve())] = ("unique_review", item.get("sha256"))

    operations: list[dict[str, Any]] = []
    skipped = 0
    seen: set[str] = set()

    for raw_path in selected_paths:
        resolved = str(Path(raw_path).resolve())
        if resolved in seen:
            continue
        seen.add(resolved)
        meta = allowed.get(resolved)
        if meta is None:
            skipped += 1
            continue
        src = Path(resolved)
        if not src.exists():
            skipped += 1
            continue
        gid, sha = meta
        if mode == "review":
            dst = _unique_destination(input_dir / "_CleanupFolder" / gid / src.name)
            if not dry_run:
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(src), str(dst))
            operations.append(
                {
                    "action": "move",
                    "src": str(src),
                    "dst": str(dst),
                    "sha256": sha,
                    "group_id": gid,
                }
            )
        else:
            if not dry_run:
                from send2trash import send2trash  # type: ignore[import-not-found]

                send2trash(str(src))
            operations.append(
                {
                    "action": "trash",
                    "src": str(src),
                    "dst": None,
                    "sha256": sha,
                    "group_id": gid,
                }
            )

    manifest = {
        "version": 1,
        "mode": mode,
        "dry_run": dry_run,
        "created_at": time.time(),
        "plan_path": str(plan_file.resolve()),
        "operations": operations,
    }
    out_manifest.parent.mkdir(parents=True, exist_ok=True)
    with out_manifest.open("w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    return out_manifest, len(operations), skipped


def apply_albums_plan(
    albums: list[dict[str, Any]],
    album_output_dir: Path | str,
    mode: str = "copy",
    manifest_path: Path | str | None = None,
    allowed_paths: set[str] | None = None,
    dry_run: bool = False,
) -> tuple[Path, int, int]:
    """Copy or move photos into user-edited album folders. Returns (manifest_path, applied, skipped)."""
    if mode not in ("copy", "move"):
        raise ValueError(f"Unsupported album mode: {mode}. Use 'copy' or 'move'.")

    out_root = Path(album_output_dir)
    out_manifest = Path(manifest_path) if manifest_path else out_root / "albums_manifest.json"
    operations: list[dict[str, Any]] = []
    skipped = 0

    for alb in albums:
        if not alb.get("enabled", True):
            continue
        raw_name = str(alb.get("folder_name") or "").strip()
        # Prevent path traversal in edited folder names
        folder = raw_name.replace("/", "_").replace("\\", "_").replace("..", "_").strip(" .")
        if not folder:
            continue
        for item in alb.get("photos", []):
            src_str = item["path"] if isinstance(item, dict) else str(item)
            resolved = str(Path(src_str).resolve())
            if allowed_paths is not None and resolved not in allowed_paths:
                skipped += 1
                continue
            src = Path(resolved)
            if not src.exists():
                skipped += 1
                continue
            dst = _unique_destination(out_root / folder / src.name)
            if mode == "move":
                if not dry_run:
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(src), str(dst))
                action = "move"
            else:
                if not dry_run:
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(str(src), str(dst))
                action = "copy"
            operations.append(
                {
                    "action": action,
                    "src": str(src),
                    "dst": str(dst),
                    "album_id": alb.get("album_id"),
                    "folder_name": folder,
                }
            )

    manifest = {
        "version": 1,
        "mode": f"album-{mode}",
        "dry_run": dry_run,
        "created_at": time.time(),
        "operations": operations,
    }
    out_manifest.parent.mkdir(parents=True, exist_ok=True)
    with out_manifest.open("w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    return out_manifest, len(operations), skipped


def undo_manifest(manifest_path: Path | str, dry_run: bool = False) -> tuple[int, int]:
    """Reverse operations recorded in manifest.json. Returns (restored_count, skipped_count)."""
    mf = Path(manifest_path)
    with mf.open("r", encoding="utf-8") as fh:
        manifest = json.load(fh)

    restored = 0
    skipped = 0
    for op in reversed(manifest.get("operations", [])):
        action = op.get("action")
        src = Path(op["src"])
        dst_str = op.get("dst")
        if action == "move" and dst_str:
            dst = Path(dst_str)
            if not dst.exists():
                skipped += 1
                continue
            target = _unique_destination(src) if src.exists() else src
            if not dry_run:
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(dst), str(target))
            restored += 1
        elif action == "copy" and dst_str:
            dst = Path(dst_str)
            if not dst.exists():
                skipped += 1
                continue
            if not dry_run:
                dst.unlink()
            restored += 1
        else:
            # Trash actions must be restored from the OS Recycle Bin manually
            skipped += 1
    return restored, skipped
