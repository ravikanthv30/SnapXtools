from __future__ import annotations

import math
from dataclasses import dataclass, field

from .cache import FaceRecord, PhotoRecord
from .config import RankingConfig

_SEVERE_DEFECT_BADGES = {"Blurry Face", "Blurry", "Eyes Closed", "Edge-Cropped", "Head Down"}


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
    dist = math.sqrt(dx * dx + dy * dy) / math.sqrt(0.5)
    dist = min(1.0, max(0.0, dist))
    return 1.0 - dist, dist


def _is_edge_cropped(face: FaceRecord, margin: float) -> bool:
    return (
        face.x1 <= margin
        or face.y1 <= margin
        or face.x2 >= 1.0 - margin
        or face.y2 >= 1.0 - margin
    )


def estimate_head_pose_5pt(face: FaceRecord) -> tuple[float, float, float] | None:
    """Estimate (pose_score [0..1], abs_yaw, pitch_ratio) from 5-pt landmarks.

    Landmarks order (YuNet): [right_eye, left_eye, nose, right_mouth, left_mouth].
    - abs_yaw: 0.0 = straight ahead, >0.35 = noticeably turned sideways.
    - pitch_ratio: ~0.45-0.60 = level, >0.72 = head tilted noticeably down.
    """
    lm = face.landmarks
    if not lm or len(lm) < 5:
        return None
    re_x, re_y = lm[0]
    le_x, le_y = lm[1]
    n_x, n_y = lm[2]
    rm_x, rm_y = lm[3]
    lm_x, lm_y = lm[4]

    eye_mid_x = 0.5 * (re_x + le_x)
    eye_mid_y = 0.5 * (re_y + le_y)
    mouth_mid_y = 0.5 * (rm_y + lm_y)

    eye_dist = math.hypot(le_x - re_x, le_y - re_y)
    vert_span = mouth_mid_y - eye_mid_y
    if eye_dist < 1e-4 or vert_span < 1e-4:
        return None

    abs_yaw = abs(n_x - eye_mid_x) / eye_dist
    pitch_ratio = (n_y - eye_mid_y) / vert_span

    yaw_score = max(0.0, min(1.0, 1.0 - abs_yaw / 0.55))
    # Sweet spot for pitch_ratio is around 0.48 - 0.62
    pitch_err = max(0.0, abs(pitch_ratio - 0.55) - 0.08)
    pitch_score = max(0.0, min(1.0, 1.0 - pitch_err / 0.30))

    pose_score = 0.55 * yaw_score + 0.45 * pitch_score
    return pose_score, abs_yaw, pitch_ratio


def _is_portrait_bokeh(photo: PhotoRecord, pface: FaceRecord | None, cfg: RankingConfig) -> bool:
    """Detect intentional shallow depth-of-field portraits via EXIF aperture or face/bg sharpness ratio."""
    if pface is None:
        return False
    if photo.f_number is not None and photo.f_number <= cfg.portrait_fnumber_max:
        return True
    if photo.bg_sharpness is not None and photo.bg_sharpness > 1e-3:
        ratio = pface.sharpness / photo.bg_sharpness
        if ratio >= cfg.portrait_bokeh_ratio:
            return True
    return False


def _robust_sharp_norm(val: float, values: list[float]) -> float:
    """Log-scaled normalization capped at 3x median so a single noisy outlier can't crush smooth skin."""
    if not values or val <= 0.0:
        return 0.0
    svals = sorted(v for v in values if v > 0.0)
    if not svals:
        return 1.0
    med = svals[len(svals) // 2]
    cap = min(svals[-1], max(med * 3.0, svals[-1] if len(svals) <= 2 else med * 3.0))
    clamped = min(val, cap)
    return max(0.0, min(1.0, math.log1p(clamped) / math.log1p(max(1e-6, cap))))


def _prominent_face_count(photo: PhotoRecord, area_ratio: float = 0.25, min_score: float = 0.55) -> int:
    valid = [f for f in photo.faces if f.det_score >= min_score and f.area > 0.0]
    if not valid:
        return 0
    max_area = max(f.area for f in valid)
    return sum(1 for f in valid if f.area >= area_ratio * max_area)


def rank_group(photos: list[PhotoRecord], cfg: RankingConfig) -> list[RankedPhoto]:
    """Score every photo in a group and flag 1..K clean KEEPER shot(s)."""
    if not photos:
        return []

    max_sharp = max((p.sharpness for p in photos), default=0.0)
    max_pixels = max((max(1, p.width * p.height) for p in photos), default=1)
    log_max_px = math.log(max(2, max_pixels))

    group_has_faces = any(bool(p.faces) for p in photos)
    primary_faces = [_primary_face(p) for p in photos]
    face_sharps = [f.sharpness for f in primary_faces if f is not None]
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

        is_portrait = _is_portrait_bokeh(photo, pface, cfg)
        use_portrait_weights = group_has_faces and pface is not None
        w_full = cfg.weight_sharpness_full_with_face if use_portrait_weights else cfg.weight_sharpness_full
        w_face = cfg.weight_sharpness_face_with_face if use_portrait_weights else cfg.weight_sharpness_face

        weighted_sum = w_full * sharp_norm + cfg.weight_resolution * res_norm
        total_weight = w_full + cfg.weight_resolution

        penalties = 0.0
        face_sharp_norm: float | None = None
        face_size_norm: float | None = None
        centering_norm: float | None = None
        pose_norm: float | None = None
        eyes_open_val: float | None = None
        is_full_blurry = max_sharp > 1e-6 and sharp_norm < cfg.blurry_ratio_threshold

        if group_has_faces:
            if pface is not None:
                # Robust log/capped face sharpness — avoids noisy-crop outlier crushing smooth kid skin
                face_sharp_norm = _robust_sharp_norm(pface.sharpness, face_sharps)
                weighted_sum += w_face * face_sharp_norm
                total_weight += w_face
                if face_sharp_norm < cfg.blurry_ratio_threshold and pface.sharpness < cfg.blurry_face_abs_min:
                    badges.append("Blurry Face")
                # Portrait bokeh protection: don't flag soft background as "Blurry" when portrait DOF or face is sharp
                if is_full_blurry and not is_portrait and face_sharp_norm < 0.72:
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

                # 5-pt Head Pose (straight-on yaw + level pitch)
                pose_info = estimate_head_pose_5pt(pface)
                head_down = False
                if pose_info is not None:
                    pose_norm, _abs_yaw, pitch_ratio = pose_info
                    weighted_sum += cfg.weight_head_pose * pose_norm
                    total_weight += cfg.weight_head_pose
                    if pitch_ratio > cfg.head_down_pitch_threshold:
                        head_down = True
                        penalties += cfg.head_down_penalty
                        badges.append("Head Down")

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
                            penalties += cfg.eyes_heuristic_penalty
                            badges.append("Check Eyes")
                elif pface.eye_source == "occluded" and head_down:
                    # Only penalize occluded primary-face eyes when tilted down (not sunglasses straight-on)
                    penalties += cfg.eyes_heuristic_penalty
            else:
                if is_full_blurry:
                    badges.append("Blurry")
                badges.append("No Face")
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
                    "head_pose_norm": round(pose_norm, 3) if pose_norm is not None else None,
                    "eyes_open": round(eyes_open_val, 3) if eyes_open_val is not None else None,
                    "portrait_bokeh": is_portrait,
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

    # If photos in the same group have different prominent-face counts (e.g. 1 vs 2 vs 3 people),
    # badge each count clearly and keep at least 1 KEEPER per distinct count so the user decides!
    if cfg.keep_one_per_face_count:
        counts = [_prominent_face_count(r.photo) for r in ranked]
        distinct_counts = set(counts)
        if len(distinct_counts) > 1:
            seen_counts: set[int] = set()
            for rp, cnt in zip(ranked, counts):
                label = "No Person" if cnt == 0 else ("1 Person" if cnt == 1 else f"{cnt} People")
                if label not in rp.badges:
                    rp.badges.append(label)
                if cnt not in seen_counts:
                    seen_counts.add(cnt)
                    rp.is_keeper = True
                    if "Diff People Count" not in rp.badges and rp is not ranked[0]:
                        rp.badges.append("Diff People Count")

    # Multi-keeper support: keep additional top clean shots in medium/large bursts
    if cfg.multi_keeper_enabled and len(ranked) >= 4:
        max_k = cfg.max_keepers_large_group if len(ranked) >= 6 else cfg.max_keepers_medium_group
        kept = sum(1 for r in ranked if r.is_keeper)
        for rp in ranked[1:]:
            if kept >= max_k:
                break
            if rp.is_keeper:
                continue
            if rp.score >= cfg.multi_keeper_min_score and not (_SEVERE_DEFECT_BADGES & set(rp.badges)):
                rp.is_keeper = True
                kept += 1

    return ranked


def flag_solo_photo(photo: PhotoRecord, cfg: RankingConfig) -> list[str]:
    """Return quality-review badges for a unique (non-duplicate) photo, if any."""
    badges: list[str] = []
    pface = _primary_face(photo)
    is_portrait = _is_portrait_bokeh(photo, pface, cfg)
    if pface is not None:
        if _is_edge_cropped(pface, cfg.edge_crop_margin):
            badges.append("Edge-Cropped")
        _, dist = _center_score(pface)
        if dist > cfg.off_center_threshold:
            badges.append("Off-Center")
        if not is_portrait and photo.sharpness < cfg.solo_blurry_sharpness_threshold and pface.sharpness < cfg.blurry_face_abs_min:
            badges.append("Blurry")
        elif pface.sharpness < cfg.blurry_face_abs_min:
            badges.append("Blurry Face")
        pose_info = estimate_head_pose_5pt(pface)
        if pose_info is not None and pose_info[2] > cfg.head_down_pitch_threshold:
            badges.append("Head Down")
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
