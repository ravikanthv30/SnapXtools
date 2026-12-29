from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class ClusteringConfig:
    time_window_minutes: float = 5.0
    gps_radius_meters: float = 150.0
    require_same_orientation: bool = True
    require_same_face_count: bool = False
    prominent_face_area_ratio: float = 0.25
    prominent_face_min_score: float = 0.55
    max_group_span_seconds: float = 120.0
    require_face_match_when_both_have_faces: bool = True
    min_same_person_face_sim: float = 0.58
    burst_tight_window_seconds: float = 10.0
    scene_threshold_tier1: float = 0.87
    scene_threshold_tier1_non_burst: float = 0.922
    scene_threshold_tier2: float = 0.89
    scene_threshold_tier2_non_burst: float = 0.935
    face_threshold: float = 0.72
    face_scene_floor_tier1: float = 0.81
    face_scene_floor_tier1_non_burst: float = 0.925
    face_scene_floor_tier2: float = 0.84
    enable_no_exif_fallback: bool = True
    strict_scene_threshold: float = 0.93
    strict_face_threshold: float = 0.75
    strict_face_scene_floor: float = 0.86
    fallback_scene_threshold_tier1: float = 0.90
    fallback_scene_threshold_tier2: float = 0.93
    fallback_strict_scene_threshold: float = 0.96


@dataclass
class RankingConfig:
    weight_sharpness_full: float = 0.25
    weight_sharpness_face: float = 0.25
    weight_sharpness_full_with_face: float = 0.10
    weight_sharpness_face_with_face: float = 0.34
    weight_resolution: float = 0.12
    weight_face_size_clarity: float = 0.14
    weight_centering: float = 0.10
    weight_head_pose: float = 0.10
    weight_eyes_open: float = 0.10
    eyes_closed_threshold: float = 0.35
    eyes_closed_penalty: float = 0.35
    eyes_heuristic_penalty: float = 0.05
    head_down_pitch_threshold: float = 0.72
    head_down_penalty: float = 0.16
    edge_crop_margin: float = 0.01
    edge_crop_penalty: float = 0.18
    off_center_threshold: float = 0.55
    blurry_ratio_threshold: float = 0.45
    blurry_face_abs_min: float = 18.0
    portrait_bokeh_ratio: float = 1.6
    portrait_fnumber_max: float = 2.8
    solo_blurry_sharpness_threshold: float = 180.0
    lower_res_ratio_threshold: float = 0.60
    multi_keeper_enabled: bool = True
    keep_one_per_face_count: bool = True
    multi_keeper_min_score: float = 0.80
    max_keepers_small_group: int = 1
    max_keepers_medium_group: int = 2
    max_keepers_large_group: int = 3


@dataclass
class AlbumsConfig:
    home_query: str | None = None
    home_lat: float | None = None
    home_lon: float | None = None
    home_radius_km: float = 10.0
    auto_detect_home: bool = True
    trip_min_distance_km: float = 80.0
    trip_max_gap_hours: float = 48.0
    trip_radius_km: float = 100.0
    outing_max_gap_hours: float = 8.0
    outing_radius_km: float = 15.0
    outing_min_photos: int = 4
    home_event_min_photos: int = 10
    trip_attach_no_gps_hours: float = 6.0
    label_min_score: float = 0.25
    label_min_margin: float = 0.025
    label_min_photo_fraction: float = 0.30
    use_offline_reverse_geocode: bool = True
    folder_prefix: str = "Albums"
    metro_aliases: dict[str, str] = field(default_factory=dict)
    landmarks: list[dict[str, Any]] = field(default_factory=list)
    neutral_labels: dict[str, str] = field(default_factory=dict)
    labels: dict[str, str] = field(default_factory=dict)


@dataclass
class AppConfig:
    raw: dict[str, Any]
    base_dir: Path
    supported_extensions: set[str]
    providers: list[str]
    models: dict[str, Any]
    clustering: ClusteringConfig
    ranking: RankingConfig
    albums: AlbumsConfig

    @property
    def models_dir(self) -> Path:
        raw_dir = Path(self.models.get("dir", "models"))
        return raw_dir if raw_dir.is_absolute() else self.base_dir / raw_dir


def load_config(path: Path | str | None = None) -> AppConfig:
    base_dir = Path(__file__).resolve().parent.parent
    cfg_path = Path(path) if path else base_dir / "config.json"
    with cfg_path.open("r", encoding="utf-8") as fh:
        raw = json.load(fh)

    exts = {e.lower() for e in raw.get("supported_extensions", [".jpg", ".jpeg", ".png", ".webp"])}
    providers = list(raw.get("providers", ["CPUExecutionProvider"]))
    models = dict(raw.get("models", {}))

    return AppConfig(
        raw=raw,
        base_dir=cfg_path.resolve().parent,
        supported_extensions=exts,
        providers=providers,
        models=models,
        clustering=ClusteringConfig(**raw.get("clustering", {})),
        ranking=RankingConfig(**raw.get("ranking", {})),
        albums=AlbumsConfig(**raw.get("albums", {})),
    )
