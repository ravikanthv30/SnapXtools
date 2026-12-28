"""Small cross-platform helpers for default photo directories and native folder selection."""

from __future__ import annotations

import os
from pathlib import Path


def default_photo_dir(preferred: str | None = None) -> str:
    """Return a sensible default photo folder (prefers DCIM on phones, Pictures on desktop)."""
    if preferred:
        p = Path(preferred)
        if p.exists():
            return str(p)

    # Common Android / phone DCIM locations
    android_candidates = [
        Path("/storage/emulated/0/DCIM/Camera"),
        Path("/storage/emulated/0/DCIM"),
        Path("/sdcard/DCIM/Camera"),
        Path("/sdcard/DCIM"),
        Path.home() / "DCIM" / "Camera",
        Path.home() / "DCIM",
    ]
    for cand in android_candidates:
        try:
            if cand.exists() and cand.is_dir():
                return str(cand)
        except Exception:
            continue

    # Desktop fallback
    for cand in (
        Path.home() / "Pictures",
        Path.home() / "OneDrive" / "Pictures",
        Path.cwd(),
    ):
        try:
            if cand.exists() and cand.is_dir():
                return str(cand)
        except Exception:
            continue

    return "DCIM" if os.name == "posix" else str(Path.cwd())


def browse_folder_dialog(initial_dir: str | None = None) -> str | None:
    """Open a native OS folder-picker dialog via stdlib tkinter (returns None if cancelled/unavailable)."""
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        try:
            root.attributes("-topmost", True)
        except Exception:
            pass
        init = initial_dir if (initial_dir and Path(initial_dir).is_dir()) else default_photo_dir()
        chosen = filedialog.askdirectory(initialdir=init, title="Select photo folder")
        root.destroy()
        return str(Path(chosen)) if chosen else None
    except Exception:
        return None
