"""One-time downloader for local ONNX models (100% offline at runtime after setup)."""

from __future__ import annotations

import json
import sys
import time
import urllib.request
from pathlib import Path

USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) SnapXtools/0.1"


def _download(url: str, dest: Path, retries: int = 3) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        print(f"[skip] Already exists: {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"[download] {url}\n        -> {dest}")

    last_exc: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=60) as resp:
                total = int(resp.headers.get("Content-Length") or 0)
                done = 0
                with tmp.open("wb") as out:
                    while True:
                        chunk = resp.read(256 * 1024)
                        if not chunk:
                            break
                        out.write(chunk)
                        done += len(chunk)
                        if total > 0:
                            pct = done * 100.0 / total
                            print(
                                f"\r  {pct:5.1f}% ({done / 1e6:6.1f} / {total / 1e6:6.1f} MB)",
                                end="",
                                flush=True,
                            )
            if total > 0:
                print()
            tmp.replace(dest)
            print(f"[done] Saved {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)")
            return
        except Exception as exc:
            last_exc = exc
            if tmp.exists():
                tmp.unlink(missing_ok=True)
            if attempt < retries:
                print(f"\n  [retry {attempt}/{retries}] {exc}")
                time.sleep(1.5 * attempt)

    assert last_exc is not None
    raise last_exc


def main() -> int:
    root = Path(__file__).resolve().parent
    cfg = json.loads((root / "config.json").read_text(encoding="utf-8"))
    models_cfg = cfg["models"]
    models_dir = root / models_cfg.get("dir", "models")

    targets = [
        (models_cfg["clip_vision"]["url"], models_dir / models_cfg["clip_vision"]["file"]),
        (models_cfg["clip_text"]["url"], models_dir / models_cfg["clip_text"]["file"]),
        (models_cfg["clip_text"]["tokenizer_url"], models_dir / models_cfg["clip_text"]["tokenizer_file"]),
        (models_cfg["face_detector"]["url"], models_dir / models_cfg["face_detector"]["file"]),
        (models_cfg["face_embedder"]["url"], models_dir / models_cfg["face_embedder"]["file"]),
    ]

    failed: list[tuple[str, Path, Exception]] = []
    for url, dest in targets:
        try:
            _download(url, dest)
        except Exception as exc:
            print(f"\n[error] Failed to download {dest.name}: {exc}", file=sys.stderr)
            failed.append((url, dest, exc))

    if failed:
        print("\nSome files failed to download. You can download them in your browser and place them here:")
        for url, dest, _exc in failed:
            print(f"  - {dest}\n    from: {url}")
        return 1

    print("\nAll required ONNX models are ready in:", models_dir)
    print("Optional: drop an eye open/closed classifier at", models_dir / "eye_state.onnx")
    print("          or pass `--eye-heuristic` to use the built-in approximate eye check.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
