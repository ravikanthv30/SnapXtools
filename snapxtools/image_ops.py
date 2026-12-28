from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from .metadata import PhotoMetadata, extract_metadata_from_exif

_HEIF_REGISTERED = False


def _ensure_heif_support() -> None:
    global _HEIF_REGISTERED
    if _HEIF_REGISTERED:
        return
    try:
        import pillow_heif  # type: ignore[import-not-found]

        pillow_heif.register_heif_opener()
    except Exception:
        pass
    _HEIF_REGISTERED = True


def compute_sha256(path: Path | str, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            buf = fh.read(chunk_size)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def load_image_and_metadata(path: Path | str) -> tuple[Any, PhotoMetadata]:
    """Load an image as EXIF-oriented RGB PIL.Image alongside parsed EXIF metadata."""
    _ensure_heif_support()
    from PIL import Image, ImageOps

    with Image.open(path) as img:
        exif = None
        try:
            exif = img.getexif()
        except Exception:
            exif = None
        meta = extract_metadata_from_exif(exif, path)
        oriented = ImageOps.exif_transpose(img)
        rgb = oriented.convert("RGB")
        rgb.load()
    return rgb, meta


def laplacian_variance(rgb_or_gray: Any, max_side: int = 512) -> float:
    """Pure-NumPy Laplacian variance sharpness score (higher = sharper)."""
    import numpy as np
    from PIL import Image

    if isinstance(rgb_or_gray, Image.Image):
        img = rgb_or_gray.convert("L")
        if max(img.size) > max_side:
            img = img.copy()
            img.thumbnail((max_side, max_side), Image.Resampling.BILINEAR)
        arr = np.asarray(img, dtype=np.float32)
    else:
        arr = np.asarray(rgb_or_gray, dtype=np.float32)
        if arr.ndim == 3:
            arr = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]

    if arr.shape[0] < 3 or arr.shape[1] < 3:
        return 0.0

    lap = (
        arr[:-2, 1:-1]
        + arr[2:, 1:-1]
        + arr[1:-1, :-2]
        + arr[1:-1, 2:]
        - 4.0 * arr[1:-1, 1:-1]
    )
    return float(lap.var())


def estimate_similarity_transform_5pt(src_pts: Any, dst_pts: Any) -> Any:
    """Estimate a 2D similarity transform (Umeyama) mapping src_pts (5x2) -> dst_pts (5x2)."""
    import numpy as np

    src = np.asarray(src_pts, dtype=np.float64)
    dst = np.asarray(dst_pts, dtype=np.float64)
    n = src.shape[0]

    src_mean = src.mean(axis=0)
    dst_mean = dst.mean(axis=0)
    src_c = src - src_mean
    dst_c = dst - dst_mean

    src_var = float(np.sum(src_c ** 2) / n)
    if src_var < 1e-12:
        mat = np.eye(2, dtype=np.float64)
        t = dst_mean - src_mean
        return np.array([[mat[0, 0], mat[0, 1], t[0]], [mat[1, 0], mat[1, 1], t[1]]], dtype=np.float64)

    cov = (dst_c.T @ src_c) / n
    u, s, vt = np.linalg.svd(cov)
    d = np.ones((2,), dtype=np.float64)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        d[1] = -1.0
    rot = u @ np.diag(d) @ vt
    scale = float(np.sum(s * d) / src_var)
    t = dst_mean - scale * (rot @ src_mean)
    return np.array(
        [
            [scale * rot[0, 0], scale * rot[0, 1], t[0]],
            [scale * rot[1, 0], scale * rot[1, 1], t[1]],
        ],
        dtype=np.float64,
    )


def align_face_5pt(rgb_image: Any, landmarks_px: list[list[float]], output_size: int = 112) -> Any:
    """Warp an RGB PIL.Image to a standard ArcFace/SFace 112x112 aligned crop using Pillow."""
    import numpy as np
    from PIL import Image

    # Standard 5-point template for 112x112 (right_eye, left_eye, nose, right_mouth, left_mouth)
    template = np.array(
        [
            [38.2946, 51.6963],
            [73.5318, 51.5014],
            [56.0252, 71.7366],
            [41.5493, 92.3655],
            [70.7299, 92.2041],
        ],
        dtype=np.float64,
    )
    if output_size != 112:
        template *= float(output_size) / 112.0

    # Pillow Image.transform(AFFINE) expects inverse mapping (dst -> src)
    inv_m = estimate_similarity_transform_5pt(template, landmarks_px)
    coeffs = (
        float(inv_m[0, 0]),
        float(inv_m[0, 1]),
        float(inv_m[0, 2]),
        float(inv_m[1, 0]),
        float(inv_m[1, 1]),
        float(inv_m[1, 2]),
    )
    return rgb_image.transform(
        (output_size, output_size),
        Image.Transform.AFFINE,
        coeffs,
        resample=Image.Resampling.BILINEAR,
    )


def crop_normalized_box(rgb_image: Any, x1: float, y1: float, x2: float, y2: float, pad: float = 0.0) -> Any:
    w, h = rgb_image.size
    bw = x2 - x1
    bh = y2 - y1
    px1 = max(0, int(round((x1 - pad * bw) * w)))
    py1 = max(0, int(round((y1 - pad * bh) * h)))
    px2 = min(w, int(round((x2 + pad * bw) * w)))
    py2 = min(h, int(round((y2 + pad * bh) * h)))
    if px2 <= px1 or py2 <= py1:
        return rgb_image.crop((0, 0, min(w, 1), min(h, 1)))
    return rgb_image.crop((px1, py1, px2, py2))


def create_thumbnail_data_uri(path: Path | str, max_side: int = 320, quality: int = 78) -> str | None:
    import base64
    from io import BytesIO

    _ensure_heif_support()
    from PIL import Image, ImageOps

    try:
        with Image.open(path) as img:
            img = ImageOps.exif_transpose(img).convert("RGB")
            img.thumbnail((max_side, max_side), Image.Resampling.BILINEAR)
            buf = BytesIO()
            img.save(buf, format="JPEG", quality=quality)
            encoded = base64.b64encode(buf.getvalue()).decode("ascii")
            return f"data:image/jpeg;base64,{encoded}"
    except Exception:
        return None
