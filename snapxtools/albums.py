from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from .cache import PhotoRecord
from .clustering import cosine_similarity
from .config import AlbumsConfig
from .metadata import haversine_meters


@dataclass
class PlaceInfo:
    city: str
    admin1: str = ""
    admin2: str = ""
    cc: str = ""
    display: str = ""
    landmark: str | None = None


@dataclass
class AlbumProposal:
    album_id: str
    folder_name: str
    album_kind: str  # 'trip' | 'outing' | 'event'
    date_label: str
    date_range_label: str
    place_label: str | None
    event_tag: str | None
    event_score: float | None
    event_margin: float | None
    photos: list[PhotoRecord] = field(default_factory=list)


@dataclass
class AlbumPlanResult:
    albums: list[AlbumProposal]
    skipped_photos: list[dict[str, Any]]
    home_info: dict[str, Any]


def _slugify(text: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9]+", "_", text.strip())
    return cleaned.strip("_") or "Album"


def _rg_lookup(lat: float, lon: float) -> dict[str, str] | None:
    try:
        import reverse_geocoder as rg  # type: ignore[import-not-found]

        results = rg.search([(lat, lon)], mode=1, verbose=False)
        if results:
            return dict(results[0])
    except Exception:
        pass
    return None


def resolve_home_query_offline(query: str) -> tuple[float, float, str] | None:
    """Resolve a city name like 'Poway' or 'Poway, CA' completely offline using reverse_geocoder's dataset."""
    try:
        import reverse_geocoder as rg  # type: ignore[import-not-found]

        raw = query.strip()
        if not raw:
            return None
        parts = [p.strip().lower() for p in raw.split(",") if p.strip()]
        city_q = parts[0]
        region_q = parts[1] if len(parts) > 1 else None

        geo = rg.RGeocoder(mode=1, verbose=False)
        for loc in geo.locations:
            name = str(loc.get("name", "")).lower()
            admin1 = str(loc.get("admin1", "")).lower()
            cc = str(loc.get("cc", "")).lower()
            if name == city_q:
                if region_q is None or region_q in admin1 or region_q == cc:
                    return float(loc["lat"]), float(loc["lon"]), str(loc.get("name", raw))
        # Soft substring fallback
        for loc in geo.locations:
            if city_q in str(loc.get("name", "")).lower():
                return float(loc["lat"]), float(loc["lon"]), str(loc.get("name", raw))
    except Exception:
        pass
    return None


def _match_landmark(lat: float, lon: float, landmarks: list[dict[str, Any]]) -> str | None:
    best_name: str | None = None
    best_dist = float("inf")
    for lm in landmarks:
        try:
            d_km = haversine_meters(lat, lon, float(lm["lat"]), float(lm["lon"])) / 1000.0
            rad_km = float(lm.get("radius_km", 1.0))
            if d_km <= rad_km and d_km < best_dist:
                best_dist = d_km
                best_name = _slugify(str(lm["name"]))
        except Exception:
            continue
    return best_name


def _resolve_place(lat: float, lon: float, cfg: AlbumsConfig, allow_landmark: bool = True) -> PlaceInfo:
    landmark = _match_landmark(lat, lon, cfg.landmarks) if allow_landmark else None
    if cfg.use_offline_reverse_geocode:
        info = _rg_lookup(lat, lon)
        if info:
            city = str(info.get("name") or "")
            admin1 = str(info.get("admin1") or "")
            admin2 = str(info.get("admin2") or "")
            cc = str(info.get("cc") or "")
            alias_key = f"{city}|{admin1}|{cc}"
            display = cfg.metro_aliases.get(alias_key) or _slugify(city)
            return PlaceInfo(
                city=city,
                admin1=admin1,
                admin2=admin2,
                cc=cc,
                display=display,
                landmark=landmark,
            )
    fallback = f"Loc_{lat:.2f}_{lon:.2f}".replace("-", "m")
    return PlaceInfo(city=fallback, display=landmark or fallback, landmark=landmark)


def _offline_place_label(lat: float, lon: float, use_reverse_geocoder: bool) -> str:
    """Simple helper kept for quick offline city lookup checks."""
    if use_reverse_geocoder:
        info = _rg_lookup(lat, lon)
        if info and info.get("name"):
            return _slugify(str(info["name"]))
    return f"Loc_{lat:.2f}_{lon:.2f}".replace("-", "m")


def _centroid_gps(photos: list[PhotoRecord]) -> tuple[float, float] | None:
    coords = [(p.gps_lat, p.gps_lon) for p in photos if p.gps_lat is not None and p.gps_lon is not None]
    if not coords:
        return None
    return sum(c[0] for c in coords) / len(coords), sum(c[1] for c in coords) / len(coords)


def _detect_home_location(photos: list[PhotoRecord], cfg: AlbumsConfig) -> tuple[tuple[float, float] | None, str, str | None]:
    """Return ((lat, lon) | None, source, label)."""
    if cfg.home_lat is not None and cfg.home_lon is not None:
        p = _resolve_place(cfg.home_lat, cfg.home_lon, cfg, allow_landmark=False)
        return (cfg.home_lat, cfg.home_lon), "config_coords", p.display

    if cfg.home_query:
        resolved = resolve_home_query_offline(cfg.home_query)
        if resolved is not None:
            return (resolved[0], resolved[1]), "query", _slugify(resolved[2])

    if not cfg.auto_detect_home:
        return None, "disabled", None

    # Auto-detect: ~15 km grid bucket appearing across the most distinct months, then days (>= 2 days)
    buckets: dict[tuple[int, int], tuple[set[str], set[str], list[tuple[float, float]]]] = {}
    for ph in photos:
        if ph.gps_lat is None or ph.gps_lon is None or ph.capture_ts is None:
            continue
        key = (int(round(ph.gps_lat / 0.15)), int(round(ph.gps_lon / 0.15)))
        dt = datetime.fromtimestamp(ph.capture_ts, tz=timezone.utc)
        day = dt.strftime("%Y-%m-%d")
        month = dt.strftime("%Y-%m")
        months_set, days_set, coords_list = buckets.setdefault(key, (set(), set(), []))
        months_set.add(month)
        days_set.add(day)
        coords_list.append((ph.gps_lat, ph.gps_lon))

    if not buckets:
        return None, "none", None

    best_key, (best_months, best_days, best_coords) = max(
        buckets.items(), key=lambda kv: (len(kv[1][0]), len(kv[1][1]), len(kv[1][2]))
    )
    if len(best_days) < 2:
        return None, "none", None
    lat = sum(c[0] for c in best_coords) / len(best_coords)
    lon = sum(c[1] for c in best_coords) / len(best_coords)
    p = _resolve_place(lat, lon, cfg, allow_landmark=False)
    return (lat, lon), "auto", p.display


def _month_year(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%b_%Y")


def _pick_event_tag_with_margin(
    photos: list[PhotoRecord],
    event_embs: dict[str, list[float]],
    neutral_embs: dict[str, list[float]],
    cfg: AlbumsConfig,
) -> tuple[str | None, float | None, float | None]:
    """Require an event tag to beat ALL neutral/everyday prompts by a clear margin AND photo consensus."""
    if not event_embs:
        return None, None, None
    valid = [p.scene_emb for p in photos if p.scene_emb is not None]
    if not valid:
        return None, None, None

    dim = len(valid[0])
    if any(len(v) != dim for v in valid):
        return None, None, None

    mean_emb = [sum(v[d] for v in valid) / len(valid) for d in range(dim)]
    norm = math.sqrt(sum(x * x for x in mean_emb))
    if norm > 1e-12:
        mean_emb = [x / norm for x in mean_emb]

    best_label: str | None = None
    best_score = -1.0
    for label, emb in event_embs.items():
        sc = cosine_similarity(mean_emb, emb)
        if sc > best_score:
            best_score = sc
            best_label = label

    if best_label is None or best_score < cfg.label_min_score:
        return None, round(best_score, 4) if best_score > -1.0 else None, None

    # Compare against strongest neutral prompt (prevents generic indoor portraits becoming "Birthday")
    best_neutral = max((cosine_similarity(mean_emb, nemb) for nemb in neutral_embs.values()), default=0.0)
    margin = best_score - best_neutral
    if neutral_embs and margin < cfg.label_min_margin:
        return None, round(best_score, 4), round(margin, 4)

    # Require consensus across individual photos (not just 1 lucky frame)
    target_emb = event_embs[best_label]
    votes = 0
    for v in valid:
        ev_s = cosine_similarity(v, target_emb)
        neu_s = max((cosine_similarity(v, nemb) for nemb in neutral_embs.values()), default=0.0)
        if ev_s >= cfg.label_min_score and (not neutral_embs or ev_s - neu_s >= cfg.label_min_margin * 0.5):
            votes += 1
    needed = max(1, int(math.ceil(len(valid) * cfg.label_min_photo_fraction)))
    if votes < needed:
        return None, round(best_score, 4), round(margin, 4)

    return best_label, round(best_score, 4), round(margin, 4)


def _split_segments(
    photos: list[PhotoRecord],
    max_gap_hours: float,
    max_dist_km: float,
    allow_same_admin1: bool,
    cfg: AlbumsConfig,
) -> list[list[PhotoRecord]]:
    if not photos:
        return []
    ordered = sorted(photos, key=lambda p: p.capture_ts or 0.0)
    max_gap_sec = max_gap_hours * 3600.0
    segments: list[list[PhotoRecord]] = [[ordered[0]]]
    prev_place_cache: dict[str, PlaceInfo] = {}

    def _get_p(ph: PhotoRecord) -> PlaceInfo | None:
        if ph.gps_lat is None or ph.gps_lon is None:
            return None
        key = f"{ph.gps_lat:.3f},{ph.gps_lon:.3f}"
        if key not in prev_place_cache:
            prev_place_cache[key] = _resolve_place(ph.gps_lat, ph.gps_lon, cfg, allow_landmark=False)
        return prev_place_cache[key]

    for ph in ordered[1:]:
        prev = segments[-1][-1]
        gap = (ph.capture_ts or 0.0) - (prev.capture_ts or 0.0)
        if gap > max_gap_sec:
            segments.append([ph])
            continue
        if (
            prev.gps_lat is not None
            and prev.gps_lon is not None
            and ph.gps_lat is not None
            and ph.gps_lon is not None
        ):
            dist_km = haversine_meters(prev.gps_lat, prev.gps_lon, ph.gps_lat, ph.gps_lon) / 1000.0
            if dist_km > max_dist_km:
                same_state = False
                if allow_same_admin1:
                    p1 = _get_p(prev)
                    p2 = _get_p(ph)
                    same_state = bool(p1 and p2 and p1.admin1 and p1.admin1 == p2.admin1 and p1.cc == p2.cc)
                if not same_state:
                    segments.append([ph])
                    continue
        segments[-1].append(ph)
    return segments


def _trip_place_name(photos: list[PhotoRecord], cfg: AlbumsConfig, is_outing: bool) -> str:
    places: list[PlaceInfo] = []
    seen_coords: set[tuple[int, int]] = set()
    for ph in photos:
        if ph.gps_lat is None or ph.gps_lon is None:
            continue
        gk = (int(round(ph.gps_lat * 100)), int(round(ph.gps_lon * 100)))
        if gk in seen_coords:
            continue
        seen_coords.add(gk)
        places.append(_resolve_place(ph.gps_lat, ph.gps_lon, cfg, allow_landmark=is_outing))

    if not places:
        return "Trip"

    if is_outing:
        # Prefer matched landmark (e.g., SeaWorld) when visiting a single venue
        landmarks = [p.landmark for p in places if p.landmark]
        if landmarks:
            return max(set(landmarks), key=landmarks.count)

    # Count rolled-up display names (aliases map Manhattan+NYC -> New_York, Paradise -> Las_Vegas)
    displays = [p.display for p in places if p.display]
    unique_displays = set(displays)
    if len(unique_displays) == 1:
        return next(iter(unique_displays))

    # Multiple distinct cities: roll up to shared state/region (admin1) if consistent
    admin1s = {p.admin1 for p in places if p.admin1}
    if len(admin1s) == 1:
        return _slugify(next(iter(admin1s)))

    # Otherwise pick the most frequent display name
    return max(unique_displays, key=displays.count)


def build_smart_album_plan(
    photos: list[PhotoRecord],
    cfg: AlbumsConfig,
    event_text_embeddings: dict[str, list[float]] | None = None,
    neutral_text_embeddings: dict[str, list[float]] | None = None,
) -> AlbumPlanResult:
    """Group meaningful Trips, Local Outings, and special Home Events — skipping casual daily Home photos."""
    event_embs = event_text_embeddings or {}
    neutral_embs = neutral_text_embeddings or {}

    home_coords, home_source, home_label = _detect_home_location(photos, cfg)
    home_info: dict[str, Any] = {
        "lat": home_coords[0] if home_coords else None,
        "lon": home_coords[1] if home_coords else None,
        "radius_km": cfg.home_radius_km,
        "source": home_source,
        "label": home_label,
    }

    if not photos:
        return AlbumPlanResult([], [], home_info)

    trip_photos: list[PhotoRecord] = []
    outing_photos: list[PhotoRecord] = []
    home_photos: list[PhotoRecord] = []
    no_ts_or_gps: list[PhotoRecord] = []

    for ph in photos:
        if ph.capture_ts is None:
            no_ts_or_gps.append(ph)
            continue
        if ph.gps_lat is None or ph.gps_lon is None:
            no_ts_or_gps.append(ph)
            continue
        if home_coords is None:
            # No home known -> treat timestamped GPS clusters as potential outings/trips
            trip_photos.append(ph)
            continue
        dist_km = haversine_meters(home_coords[0], home_coords[1], ph.gps_lat, ph.gps_lon) / 1000.0
        if dist_km <= cfg.home_radius_km:
            home_photos.append(ph)
        elif dist_km >= cfg.trip_min_distance_km:
            trip_photos.append(ph)
        else:
            outing_photos.append(ph)

    raw_albums: list[tuple[str, list[PhotoRecord]]] = []

    # 1. Multi-day Trips / Vacations away from home
    for seg in _split_segments(trip_photos, cfg.trip_max_gap_hours, cfg.trip_radius_km, True, cfg):
        if len(seg) >= 2:
            raw_albums.append(("trip", seg))
        else:
            no_ts_or_gps.extend(seg)

    # 2. Local Outings outside home radius (e.g. Poway home -> SeaWorld San Diego)
    for seg in _split_segments(outing_photos, cfg.outing_max_gap_hours, cfg.outing_radius_km, False, cfg):
        if len(seg) >= cfg.outing_min_photos:
            raw_albums.append(("outing", seg))
        else:
            no_ts_or_gps.extend(seg)

    # Attach no-GPS timestamped photos that fall inside an active trip window
    attach_pad = cfg.trip_attach_no_gps_hours * 3600.0
    remaining_skipped: list[tuple[PhotoRecord, str]] = []
    for ph in no_ts_or_gps:
        attached = False
        if ph.capture_ts is not None:
            for kind, seg in raw_albums:
                if kind not in ("trip", "outing"):
                    continue
                t0 = min(p.capture_ts for p in seg if p.capture_ts is not None)
                t1 = max(p.capture_ts for p in seg if p.capture_ts is not None)
                if (t0 - attach_pad) <= ph.capture_ts <= (t1 + attach_pad):
                    seg.append(ph)
                    attached = True
                    break
        if not attached:
            reason = "no_date" if ph.capture_ts is None else ("no_gps" if ph.gps_lat is None else "too_few_photos")
            remaining_skipped.append((ph, reason))

    # 3. Home photos: SKIP casual daily stuff; keep only clear celebrations or large gatherings
    for seg in _split_segments(home_photos, cfg.outing_max_gap_hours, cfg.home_radius_km, False, cfg):
        tag, _sc, _mg = _pick_event_tag_with_margin(seg, event_embs, neutral_embs, cfg)
        if tag is not None or len(seg) >= cfg.home_event_min_photos:
            raw_albums.append(("event", seg))
        else:
            for ph in seg:
                remaining_skipped.append((ph, "home_casual"))

    # Build final AlbumProposal objects ordered chronologically
    raw_albums.sort(key=lambda pair: min(p.capture_ts or 0.0 for p in pair[1]))
    proposals: list[AlbumProposal] = []
    used_names: dict[str, int] = {}

    for idx, (kind, seg) in enumerate(raw_albums, start=1):
        seg.sort(key=lambda p: (p.capture_ts or 0.0, p.path))
        ts_list = [p.capture_ts for p in seg if p.capture_ts is not None]
        t_start, t_end = min(ts_list), max(ts_list)
        d_start = datetime.fromtimestamp(t_start, tz=timezone.utc).strftime("%Y-%m-%d")
        d_end = datetime.fromtimestamp(t_end, tz=timezone.utc).strftime("%Y-%m-%d")
        date_range = d_start if d_start == d_end else f"{d_start} to {d_end}"
        month_yr = _month_year(t_start)

        place_name = _trip_place_name(seg, cfg, is_outing=(kind in ("outing", "event")))
        event_tag, event_score, event_margin = _pick_event_tag_with_margin(seg, event_embs, neutral_embs, cfg)

        if kind == "trip":
            base_name = f"{place_name}_Trip_{month_yr}"
        elif kind == "outing":
            base_name = f"{place_name}_{month_yr}"
        else:
            base_name = f"{event_tag}_{place_name}_{month_yr}" if event_tag else f"{place_name}_Event_{month_yr}"

        count = used_names.get(base_name, 0) + 1
        used_names[base_name] = count
        folder_name = base_name if count == 1 else f"{base_name}_{count:02d}"

        proposals.append(
            AlbumProposal(
                album_id=f"album_{idx:04d}",
                folder_name=folder_name,
                album_kind=kind,
                date_label=d_start,
                date_range_label=date_range,
                place_label=place_name,
                event_tag=event_tag,
                event_score=event_score,
                event_margin=event_margin,
                photos=seg,
            )
        )

    skipped_items = [
        {
            "path": ph.path,
            "size": ph.size,
            "width": ph.width,
            "height": ph.height,
            "capture_ts": ph.capture_ts,
            "ts_source": ph.ts_source,
            "gps_lat": ph.gps_lat,
            "gps_lon": ph.gps_lon,
            "reason": reason,
        }
        for ph, reason in sorted(remaining_skipped, key=lambda pair: (pair[0].capture_ts or 0.0, pair[0].path))
    ]

    return AlbumPlanResult(proposals, skipped_items, home_info)
