from __future__ import annotations

import math
from dataclasses import dataclass, field

from .cache import FaceRecord, PhotoRecord
from .config import RankingConfig


@dataclass
class RankedPhoto:
    photo: PhotoRecord
    score: float
    is_keeper: bool
    metrics: dict[str, float | None] = field(default_factory=dict)
    badges: list[str] = field(default_factory=list)


def _primary_face(photo: PhotoRecord) -> FaceRecord | None:
    if not photo.faces:
        return None
    return max(photo.faces, key=lambda f: f.area * max(0.1, f.det_score))


def _center_score(face: FaceRecord) -> tuple[float, float]:
    """Return (centering_score in [0..1], normalized distance from center in [0..1])."""
    dx = face.center_x - 0.5
    dy = face.center_y - 0.5
    dist = math.sqrt(dx * dx + dy * dy) / math.sqrt(0.5)  # half-diagonal = sqrt(0.5)
    dist = min(1.0, max(0.0, dist))
    return 1.0 - dist, dist


def _is_edge_cropped(face: FaceRecord, margin: float) -> bool:
    return (
        face.x1 <= margin
        or face.y1 <= margin
        or face.x2 >= 1.0 - margin
        or face.y2 >= 1.0 - margin
    )


def rank_group(photos: list[PhotoRecord], cfg: RankingConfig) -> list[RankedPhoto]:
    """Score every photo in a group and flag the single best KEEPER."""
    if not photos:
        return []

    max_sharp = max((p.sharpness for p in photos), default=0.0)
    max_pixels = max((max(1, p.width * p.height) for p in photos), default=1)
    log_max_px = math.log(max(2, max_pixels))

    group_has_faces = any(bool(p.faces) for p in photos)
    primary_faces = [_primary_face(p) for p in photos]
    max_face_sharp = max((f.sharpness for f in primary_faces if f is not None), default=0.0)
    max_face_area = max((f.area for f in primary_faces if f is not None), default=0.0)

    ranked: list[RankedPhoto] = []
    for photo, pface in zip(photos, primary_faces):
        badges: list[str] = []

        # Full-image sharpness [0..1]
        sharp_norm = (photo.sharpness / max_sharp) if max_sharp > 1e-6 else 1.0
        sharp_norm = max(0.0, min(1.0, sharp_norm))

        # Resolution (log-scaled) [0..1]
        px = max(1, photo.width * photo.height)
        res_norm = math.log(max(2, px)) / log_max_px
        res_norm = max(0.0, min(1.0, res_norm))
        if max_pixels > 1 and (px / max_pixels) < cfg.lower_res_ratio_threshold:
            badges.append("Lower Res")

        weighted_sum = 0.0
        total_weight = 0.0

        use_portrait_weights = group_has_faces and pface is not None
        w_full = cfg.weight_sharpness_full_with_face if use_portrait_weights else cfg.weight_sharpness_full
        w_face = cfg.weight_sharpness_face_with_face if use_portrait_weights else cfg.weight_sharpness_face

        weighted_sum += w_full * sharp_norm
        total_weight += w_full

        weighted_sum += cfg.weight_resolution * res_norm
        total_weight += cfg.weight_resolution

        penalties = 0.0
        face_sharp_norm: float | None = None
        face_size_norm: float | None = None
        centering_norm: float | None = None
        eyes_open_val: float | None = None
        is_full_blurry = max_sharp > 1e-6 and sharp_norm < cfg.blurry_ratio_threshold

        if group_has_faces:
            if pface is not None:
                # Face sharpness
                face_sharp_norm = (pface.sharpness / max_face_sharp) if max_face_sharp > 1e-6 else 1.0
                face_sharp_norm = max(0.0, min(1.0, face_sharp_norm))
                weighted_sum += w_face * face_sharp_norm
                total_weight += w_face
                if max_face_sharp > 1e-6 and face_sharp_norm < cfg.blurry_ratio_threshold:
                    badges.append("Blurry Face")
                # Portrait-mode protection: don't flag intentional bokeh as "Blurry" when the face is sharp
                if is_full_blurry and face_sharp_norm < 0.80:
                    badges.append("Blurry")

                # Face size & detection clarity
                area_norm = (pface.area / max_face_area) if max_face_area > 1e-6 else 1.0
                face_size_norm = 0.6 * max(0.0, min(1.0, area_norm)) + 0.4 * max(0.0, min(1.0, pface.det_score))
                weighted_sum += cfg.weight_face_size_clarity * face_size_norm
                total_weight += cfg.weight_face_size_clarity

                # Centering & edge-crop
                centering_norm, dist = _center_score(pface)
                weighted_sum += cfg.weight_centering * centering_norm
                total_weight += cfg.weight_centering
                if dist > cfg.off_center_threshold:
                    badges.append("Off-Center")
                if _is_edge_cropped(pface, cfg.edge_crop_margin):
                    penalties += cfg.edge_crop_penalty
                    badges.append("Edge-Cropped")

                # Eyes open across prominent faces (area >= 40% of primary face)
                prominent_faces = [
                    f
                    for f in photo.faces
                    if f.eyes_open_score is not None and f.area >= 0.4 * pface.area
                ]
                if prominent_faces:
                    scores = [f.eyes_open_score for f in prominent_faces if f.eyes_open_score is not None]
                    min_eye = min(scores)
                    avg_eye = sum(scores) / len(scores)
                    eyes_open_val = avg_eye
                    weighted_sum += cfg.weight_eyes_open * avg_eye
                    total_weight += cfg.weight_eyes_open
                    any_onnx_eye = any(f.eye_source == "onnx" for f in prominent_faces)
                    if min_eye < cfg.eyes_closed_threshold:
                        if any_onnx_eye:
                            penalties += cfg.eyes_closed_penalty
                            badges.append("Eyes Closed")
                        else:
                            # Heuristic cannot reliably distinguish sunglasses/squinting from blinks
                            penalties += cfg.eyes_heuristic_penalty
                            badges.append("Check Eyes")
            else:
                if is_full_blurry:
                    badges.append("Blurry")
                badges.append("No Face")
                # Slight penalty so a clear face shot beats a turned-away frame in the same burst
                penalties += 0.12
        elif is_full_blurry:
            badges.append("Blurry")

        base_score = (weighted_sum / total_weight) if total_weight > 0 else 0.0
        final_score = max(0.0, round(base_score - penalties, 4))

        ranked.append(
            RankedPhoto(
                photo=photo,
                score=final_score,
                is_keeper=False,
                metrics={
                    "sharpness_full": round(photo.sharpness, 1),
                    "sharpness_norm": round(sharp_norm, 3),
                    "resolution_norm": round(res_norm, 3),
                    "face_sharp_norm": round(face_sharp_norm, 3) if face_sharp_norm is not None else None,
                    "face_size_norm": round(face_size_norm, 3) if face_size_norm is not None else None,
                    "centering_norm": round(centering_norm, 3) if centering_norm is not None else None,
                    "eyes_open": round(eyes_open_val, 3) if eyes_open_val is not None else None,
                    "penalties": round(penalties, 3),
                    "face_count": len(photo.faces),
                },
                badges=badges,
            )
        )

    # Sort best first; tie-break by resolution, sharpness, then path
    ranked.sort(
        key=lambda r: (r.score, r.photo.width * r.photo.height, r.photo.sharpness, r.photo.path),
        reverse=True,
    )
    ranked[0].is_keeper = True
    return ranked


def flag_solo_photo(photo: PhotoRecord, cfg: RankingConfig) -> list[str]:
    """Return quality-review badges for a unique (non-duplicate) photo, if any."""
    badges: list[str] = []
    pface = _primary_face(photo)
    if pface is not None:
        if _is_edge_cropped(pface, cfg.edge_crop_margin):
            badges.append("Edge-Cropped")
        _, dist = _center_score(pface)
        if dist > cfg.off_center_threshold:
            badges.append("Off-Center")
        if photo.sharpness < cfg.solo_blurry_sharpness_threshold and pface.sharpness < cfg.solo_blurry_sharpness_threshold:
            badges.append("Blurry")
        elif pface.sharpness < cfg.solo_blurry_sharpness_threshold * 0.65:
            badges.append("Blurry Face")
        prominent_faces = [
            f for f in photo.faces if f.eyes_open_score is not None and f.area >= 0.4 * pface.area
        ]
        if prominent_faces:
            min_eye = min(f.eyes_open_score for f in prominent_faces if f.eyes_open_score is not None)
            if min_eye < cfg.eyes_closed_threshold:
                if any(f.eye_source == "onnx" for f in prominent_faces):
                    badges.append("Eyes Closed")
                else:
                    badges.append("Check Eyes")
    else:
        if photo.sharpness < cfg.solo_blurry_sharpness_threshold:
            badges.append("Blurry")
    return badges
