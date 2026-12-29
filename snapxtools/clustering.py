from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

from .cache import PhotoRecord
from .config import ClusteringConfig
from .metadata import haversine_meters


def cosine_similarity(a: Sequence[float] | None, b: Sequence[float] | None) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = 0.0
    na = 0.0
    nb = 0.0
    for x, y in zip(a, b):
        dot += x * y
        na += x * x
        nb += y * y
    denom = math.sqrt(na) * math.sqrt(nb)
    return dot / denom if denom > 1e-12 else 0.0


def best_face_similarity(p1: PhotoRecord, p2: PhotoRecord) -> float | None:
    embs1 = [f.emb for f in p1.faces if f.emb is not None]
    embs2 = [f.emb for f in p2.faces if f.emb is not None]
    if not embs1 or not embs2:
        return None
    best = -1.0
    for e1 in embs1:
        for e2 in embs2:
            sim = cosine_similarity(e1, e2)
            if sim > best:
                best = sim
    return best if best >= -1.0 else None


class UnionFind:
    def __init__(self, size: int) -> None:
        self.parent = list(range(size))
        self.rank = [0] * size

    def find(self, x: int) -> int:
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:
            nxt = self.parent[x]
            self.parent[x] = root
            x = nxt
        return root

    def union(self, a: int, b: int) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1
        return True


@dataclass
class MatchEdge:
    idx_a: int
    idx_b: int
    tier: str  # 'exact' | 'tier1' | 'tier2' | 'tier3'
    scene_sim: float
    face_sim: float | None
    time_delta_sec: float | None
    gps_distance_m: float | None
    reason: str


@dataclass
class PhotoGroup:
    group_id: str
    photos: list[PhotoRecord]
    edges: list[MatchEdge] = field(default_factory=list)
    low_metadata_confidence: bool = False
    match_tiers: list[str] = field(default_factory=list)
    avg_scene_sim: float = 0.0
    max_face_sim: float | None = None


def count_prominent_faces(photo: PhotoRecord, area_ratio: float = 0.25, min_score: float = 0.55) -> int:
    valid = [f for f in photo.faces if f.det_score >= min_score and f.area > 0.0]
    if not valid:
        return 0
    max_area = max(f.area for f in valid)
    return sum(1 for f in valid if f.area >= area_ratio * max_area)


def evaluate_pair(
    a: PhotoRecord,
    b: PhotoRecord,
    cfg: ClusteringConfig,
    use_fallback_scene: bool = False,
) -> MatchEdge | None:
    # 1. Exact SHA-256 duplicate
    if a.size == b.size and a.sha256 == b.sha256:
        td = abs(a.capture_ts - b.capture_ts) if (a.capture_ts is not None and b.capture_ts is not None) else None
        return MatchEdge(
            idx_a=0,
            idx_b=0,
            tier="exact",
            scene_sim=1.0,
            face_sim=1.0 if (a.faces and b.faces) else None,
            time_delta_sec=td,
            gps_distance_m=0.0 if (a.gps_lat is not None and b.gps_lat is not None) else None,
            reason="exact_sha256",
        )

    scene_sim = cosine_similarity(a.scene_emb, b.scene_emb)
    face_sim = best_face_similarity(a, b)

    # Keep portrait and landscape shots in separate groups
    if cfg.require_same_orientation:
        orient_a = "landscape" if a.width > a.height else ("portrait" if a.height > a.width else "square")
        orient_b = "landscape" if b.width > b.height else ("portrait" if b.height > b.width else "square")
        if orient_a != orient_b:
            return None

    # Keep different people-count photos in separate groups (e.g. 1 kid vs 2 kids vs 3 people),
    # while skipping fragile exact-count checks for big crowd shots (>= 5 valid faces each)
    # and allowing ±1 jitter on tight near-identical bursts with the same total face count.
    both_have_faces = bool(a.faces) and bool(b.faces)
    if cfg.require_same_face_count and both_have_faces:
        valid_a = sum(1 for f in a.faces if f.det_score >= cfg.prominent_face_min_score)
        valid_b = sum(1 for f in b.faces if f.det_score >= cfg.prominent_face_min_score)
        is_crowd_pair = valid_a >= 5 and valid_b >= 5
        if not is_crowd_pair:
            cnt_a = count_prominent_faces(a, cfg.prominent_face_area_ratio, cfg.prominent_face_min_score)
            cnt_b = count_prominent_faces(b, cfg.prominent_face_area_ratio, cfg.prominent_face_min_score)
            if cnt_a != cnt_b:
                is_near_identical_burst = (
                    a.capture_ts is not None
                    and b.capture_ts is not None
                    and abs(a.capture_ts - b.capture_ts) <= cfg.burst_tight_window_seconds
                    and scene_sim >= 0.93
                    and face_sim is not None
                    and face_sim >= 0.75
                    and abs(cnt_a - cnt_b) <= 1
                    and len(a.faces) == len(b.faces)
                    and len(a.faces) >= 3
                )
                if not is_near_identical_burst:
                    return None

    # Keep at least one photo per person even within the same timestamp/location
    if (
        cfg.require_face_match_when_both_have_faces
        and both_have_faces
        and face_sim is not None
        and face_sim < cfg.min_same_person_face_sim
    ):
        return None

    has_both_ts = a.capture_ts is not None and b.capture_ts is not None
    has_both_gps = (
        a.gps_lat is not None
        and a.gps_lon is not None
        and b.gps_lat is not None
        and b.gps_lon is not None
    )

    time_window_sec = cfg.time_window_minutes * 60.0

    # Tier 1: both have timestamp AND GPS
    if has_both_ts and has_both_gps:
        td = abs(a.capture_ts - b.capture_ts)  # type: ignore[operator]
        if td > time_window_sec:
            return None
        gd = haversine_meters(a.gps_lat, a.gps_lon, b.gps_lat, b.gps_lon)  # type: ignore[arg-type]
        if gd > cfg.gps_radius_meters:
            return None
        is_tight_burst = td <= cfg.burst_tight_window_seconds
        if use_fallback_scene:
            thr = cfg.fallback_scene_threshold_tier1
            face_floor = cfg.fallback_scene_threshold_tier1
        else:
            thr = cfg.scene_threshold_tier1 if is_tight_burst else cfg.scene_threshold_tier1_non_burst
            face_floor = cfg.face_scene_floor_tier1 if is_tight_burst else cfg.face_scene_floor_tier1_non_burst
        if scene_sim >= thr:
            return MatchEdge(0, 0, "tier1", scene_sim, face_sim, td, gd, "time+gps+scene")
        if both_have_faces and face_sim is not None and face_sim >= cfg.face_threshold:
            valid_a = sum(1 for f in a.faces if f.det_score >= cfg.prominent_face_min_score)
            valid_b = sum(1 for f in b.faces if f.det_score >= cfg.prominent_face_min_score)
            eff_floor = 0.85 if (valid_a >= 5 and valid_b >= 5 and td <= 60.0) else face_floor
            if scene_sim >= eff_floor:
                return MatchEdge(0, 0, "tier1", scene_sim, face_sim, td, gd, "time+gps+face")
        return None

    # Tier 2: both have timestamp, GPS missing on either
    if has_both_ts:
        td = abs(a.capture_ts - b.capture_ts)  # type: ignore[operator]
        if td > time_window_sec:
            return None
        is_tight_burst = td <= cfg.burst_tight_window_seconds
        if use_fallback_scene:
            thr = cfg.fallback_scene_threshold_tier2
        else:
            thr = cfg.scene_threshold_tier2 if is_tight_burst else cfg.scene_threshold_tier2_non_burst
        if scene_sim >= thr:
            return MatchEdge(0, 0, "tier2", scene_sim, face_sim, td, None, "time+scene")
        # In big crowd shots (>= 5 valid faces each) taken within a minute, allow slightly looser scene floor
        if both_have_faces and face_sim is not None and face_sim >= cfg.face_threshold:
            valid_a = sum(1 for f in a.faces if f.det_score >= cfg.prominent_face_min_score)
            valid_b = sum(1 for f in b.faces if f.det_score >= cfg.prominent_face_min_score)
            crowd_floor = 0.85 if (valid_a >= 5 and valid_b >= 5 and td <= 60.0) else cfg.face_scene_floor_tier2
            if scene_sim >= crowd_floor:
                return MatchEdge(0, 0, "tier2", scene_sim, face_sim, td, None, "time+face")
        return None

    # Tier 3: missing timestamp on either photo (stricter visual-only fallback)
    if not cfg.enable_no_exif_fallback:
        return None
    thr = cfg.fallback_strict_scene_threshold if use_fallback_scene else cfg.strict_scene_threshold
    if scene_sim >= thr:
        return MatchEdge(0, 0, "tier3", scene_sim, face_sim, None, None, "strict_scene_no_ts")
    if both_have_faces and face_sim is not None and face_sim >= cfg.strict_face_threshold and scene_sim >= cfg.strict_face_scene_floor:
        return MatchEdge(0, 0, "tier3", scene_sim, face_sim, None, None, "strict_face+scene_no_ts")
    return None


def cluster_photos(
    photos: list[PhotoRecord],
    cfg: ClusteringConfig,
    use_fallback_scene: bool = False,
) -> list[PhotoGroup]:
    """Cluster photos into similarity groups using 3-tier EXIF/Time/GPS + Scene/Face rules."""
    n = len(photos)
    if n < 2:
        return []

    uf = UnionFind(n)
    edges: list[MatchEdge] = []

    # Track face-bearing members & timestamp span per component root
    face_members: dict[int, list[int]] = {i: ([i] if photos[i].faces else []) for i in range(n)}
    comp_ts_span: dict[int, tuple[float, float]] = {
        i: (photos[i].capture_ts, photos[i].capture_ts)  # type: ignore[misc]
        for i in range(n)
        if photos[i].capture_ts is not None
    }

    def _merge_components(ri: int, rj: int) -> None:
        if ri == rj:
            return
        uf.union(ri, rj)
        new_root = uf.find(ri)
        old_root = rj if new_root == ri else ri
        if face_members.get(old_root):
            face_members.setdefault(new_root, []).extend(face_members.pop(old_root))
        else:
            face_members.pop(old_root, None)
        s_old = comp_ts_span.pop(old_root, None)
        s_new = comp_ts_span.get(new_root)
        if s_old is not None and s_new is not None:
            comp_ts_span[new_root] = (min(s_old[0], s_new[0]), max(s_old[1], s_new[1]))
        elif s_old is not None:
            comp_ts_span[new_root] = s_old

    def _can_merge(i: int, j: int) -> bool:
        ri, rj = uf.find(i), uf.find(j)
        if ri == rj:
            return False
        # Prevent transitive time drift across minutes (e.g. A~B~C~D over 5 min)
        if cfg.max_group_span_seconds > 0:
            si = comp_ts_span.get(ri)
            sj = comp_ts_span.get(rj)
            if si is not None and sj is not None:
                merged_span = max(si[1], sj[1]) - min(si[0], sj[0])
                if merged_span > cfg.max_group_span_seconds:
                    return False
        if not cfg.require_face_match_when_both_have_faces:
            return True
        # Prevent transitive chaining through a faceless photo (e.g. personA -- no_face -- personB)
        comp_i = face_members.get(ri, ())
        comp_j = face_members.get(rj, ())
        for ci in comp_i:
            for cj in comp_j:
                fsim = best_face_similarity(photos[ci], photos[cj])
                if fsim is not None and fsim < cfg.min_same_person_face_sim:
                    return False
        return True

    def _try_union(i: int, j: int, edge: MatchEdge) -> None:
        ri, rj = uf.find(i), uf.find(j)
        if ri != rj and _can_merge(i, j):
            _merge_components(ri, rj)
            edge.idx_a, edge.idx_b = i, j
            edges.append(edge)

    # 1. Exact duplicate grouping (O(n))
    by_hash: dict[tuple[int, str], list[int]] = {}
    for i, p in enumerate(photos):
        by_hash.setdefault((p.size, p.sha256), []).append(i)
    for idxs in by_hash.values():
        if len(idxs) > 1:
            base = idxs[0]
            for other in idxs[1:]:
                _merge_components(uf.find(base), uf.find(other))
                edge = evaluate_pair(photos[base], photos[other], cfg, use_fallback_scene)
                if edge is not None:
                    edge.idx_a, edge.idx_b = base, other
                    edges.append(edge)

    # 2. Timestamped window scan (O(n * k)) — fast for thousands of photos
    time_window_sec = cfg.time_window_minutes * 60.0
    ts_indices = sorted(
        (i for i in range(n) if photos[i].capture_ts is not None),
        key=lambda i: photos[i].capture_ts,  # type: ignore[arg-type, return-value]
    )
    for pos, i in enumerate(ts_indices):
        ti = photos[i].capture_ts
        assert ti is not None
        for pos2 in range(pos + 1, len(ts_indices)):
            j = ts_indices[pos2]
            tj = photos[j].capture_ts
            assert tj is not None
            if tj - ti > time_window_sec:
                break
            if photos[i].size == photos[j].size and photos[i].sha256 == photos[j].sha256:
                continue
            edge = evaluate_pair(photos[i], photos[j], cfg, use_fallback_scene)
            if edge is not None:
                _try_union(i, j, edge)

    # 3. Tier 3 fallback for photos without timestamps
    if cfg.enable_no_exif_fallback:
        no_ts_indices = [i for i in range(n) if photos[i].capture_ts is None]
        for a_pos, i in enumerate(no_ts_indices):
            # Compare against other untimestamped photos
            for j in no_ts_indices[a_pos + 1 :]:
                if photos[i].size == photos[j].size and photos[i].sha256 == photos[j].sha256:
                    continue
                edge = evaluate_pair(photos[i], photos[j], cfg, use_fallback_scene)
                if edge is not None:
                    _try_union(i, j, edge)
            # Compare against timestamped photos (strict visual-only threshold)
            for j in ts_indices:
                edge = evaluate_pair(photos[i], photos[j], cfg, use_fallback_scene)
                if edge is not None:
                    _try_union(i, j, edge)

    # Build groups (only keep groups with 2+ photos)
    members_by_root: dict[int, list[int]] = {}
    for i in range(n):
        root = uf.find(i)
        members_by_root.setdefault(root, []).append(i)

    edges_by_root: dict[int, list[MatchEdge]] = {}
    for edge in edges:
        root = uf.find(edge.idx_a)
        edges_by_root.setdefault(root, []).append(edge)

    groups: list[PhotoGroup] = []
    # Deterministic ordering: earliest timestamp (or path) first
    sorted_roots = sorted(
        (r for r, ms in members_by_root.items() if len(ms) >= 2),
        key=lambda r: min(
            (photos[i].capture_ts if photos[i].capture_ts is not None else float("inf"), photos[i].path)
            for i in members_by_root[r]
        ),
    )

    for group_num, root in enumerate(sorted_roots, start=1):
        idxs = sorted(
            members_by_root[root],
            key=lambda i: (photos[i].capture_ts if photos[i].capture_ts is not None else float("inf"), photos[i].path),
        )
        grp_edges = edges_by_root.get(root, [])
        tiers = sorted({e.tier for e in grp_edges})
        low_conf = "tier3" in tiers or any(photos[i].ts_source == "none" for i in idxs)
        avg_scene = sum(e.scene_sim for e in grp_edges) / len(grp_edges) if grp_edges else 0.0
        face_sims = [e.face_sim for e in grp_edges if e.face_sim is not None]
        max_face = max(face_sims) if face_sims else None

        groups.append(
            PhotoGroup(
                group_id=f"group_{group_num:04d}",
                photos=[photos[i] for i in idxs],
                edges=grp_edges,
                low_metadata_confidence=low_conf,
                match_tiers=tiers,
                avg_scene_sim=round(avg_scene, 4),
                max_face_sim=round(max_face, 4) if max_face is not None else None,
            )
        )

    return groups
