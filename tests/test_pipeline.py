from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from snapxtools.albums import build_smart_album_plan
from snapxtools.album_ui_server import create_album_server
from snapxtools.cache import FaceRecord, PhotoCache, PhotoRecord
from snapxtools.clustering import cluster_photos
from snapxtools.config import load_config
from snapxtools.metadata import extract_metadata_from_exif, haversine_meters, parse_filename_datetime
from snapxtools.ranking import flag_solo_photo, rank_group
from snapxtools.report import generate_html_report
from snapxtools.safe_actions import apply_plan, apply_selected_paths, undo_manifest
from snapxtools.ui_server import create_server


class TestSmartPhotoGrouper(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = load_config()

    def test_filename_date_parsing(self) -> None:
        ts1 = parse_filename_datetime("IMG_20250412_183012.jpg")
        ts2 = parse_filename_datetime("PXL_20250412_183015123.jpg")
        self.assertIsNotNone(ts1)
        self.assertIsNotNone(ts2)
        assert ts1 is not None and ts2 is not None
        self.assertAlmostEqual(ts2 - ts1, 3.123, places=2)
        self.assertIsNone(parse_filename_datetime("random_photo.jpg"))

    def test_gps_exif_and_haversine(self) -> None:
        class FakeExif:
            def get(self, _k: int) -> None:
                return None

            def get_ifd(self, key: int) -> dict:
                if key == 0x8769:
                    return {0x9003: "2025:04:12 18:30:00", 0x9291: "500"}
                if key == 0x8825:
                    return {
                        1: "N",
                        2: ((47, 1), (36, 1), (0, 1)),
                        3: "W",
                        4: ((122, 1), (19, 1), (48, 1)),
                    }
                return {}

        meta = extract_metadata_from_exif(FakeExif(), "no_date.jpg")
        self.assertEqual(meta.ts_source, "exif")
        assert meta.gps_lat is not None and meta.gps_lon is not None
        self.assertAlmostEqual(meta.gps_lat, 47.6, places=3)
        self.assertAlmostEqual(meta.gps_lon, -122.33, places=3)
        self.assertLess(haversine_meters(47.6, -122.33, 47.6005, -122.33), 100.0)

    def test_sqlite_cache_roundtrip_f32(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "cache.sqlite"
            rec = PhotoRecord(
                path="a.jpg",
                size=1234,
                mtime=5678,
                sha256="deadbeef",
                width=4000,
                height=3000,
                capture_ts=1700000000.0,
                ts_source="exif",
                gps_lat=47.6,
                gps_lon=-122.33,
                sharpness=150.5,
                scene_model="clip-test",
                scene_emb=[0.6, 0.8, 0.0],
                faces=[
                    FaceRecord(
                        face_index=0,
                        det_score=0.95,
                        x1=0.3,
                        y1=0.2,
                        x2=0.7,
                        y2=0.8,
                        landmarks=[[0.4, 0.4], [0.6, 0.4], [0.5, 0.55], [0.42, 0.68], [0.58, 0.68]],
                        sharpness=200.0,
                        eyes_open_score=0.9,
                        eye_source="onnx",
                        emb_model="sface-test",
                        emb=[1.0, 0.0],
                    )
                ],
            )
            with PhotoCache(db) as cache:
                cache.upsert_photo(rec)
                loaded = cache.get_photo(
                    "a.jpg", 1234, 5678, expected_scene_model="clip-test", expected_face_model="sface-test"
                )
            self.assertIsNotNone(loaded)
            assert loaded is not None
            self.assertAlmostEqual(loaded.scene_emb[0], 0.6, places=5)  # type: ignore[index]
            self.assertEqual(len(loaded.faces), 1)
            self.assertAlmostEqual(loaded.faces[0].emb[0], 1.0, places=5)  # type: ignore[index]
            self.assertAlmostEqual(loaded.faces[0].eyes_open_score, 0.9, places=5)  # type: ignore[arg-type]

    def test_tiered_clustering_same_person_different_angle(self) -> None:
        # p1 & p2: tight burst (<=10s), same orientation/GPS, high scene & same person -> MATCH
        p1 = PhotoRecord(
            "p1.jpg", 100, 1, "h1", 2252, 4000, 1000.0, "exif", 47.6, -122.33, 120.0,
            scene_emb=[0.90, 0.435, 0.0],
            faces=[FaceRecord(0, 0.95, 0.3, 0.2, 0.7, 0.8, None, 100.0, 0.9, "onnx", "s", [1.0, 0.0])],
        )
        p2 = PhotoRecord(
            "p2.jpg", 101, 1, "h2", 2252, 4000, 1004.0, "exif", 47.6002, -122.33, 110.0,
            # cosine with p1 ~ 0.90 (>=0.87 burst thr), face sim ~ 0.95
            scene_emb=[1.0, 0.0, 0.0],
            faces=[FaceRecord(0, 0.94, 0.32, 0.22, 0.68, 0.78, None, 95.0, 0.2, "onnx", "s", [0.95, 0.31])],
        )
        # p3: DIFFERENT person, same spot/second AND identical scene -> MUST NOT MATCH (keep 1 per person!)
        p3 = PhotoRecord(
            "p3.jpg", 102, 1, "h3", 2252, 4000, 1002.0, "exif", 47.6002, -122.33, 130.0,
            scene_emb=[0.90, 0.435, 0.0],
            faces=[FaceRecord(0, 0.96, 0.3, 0.2, 0.7, 0.8, None, 130.0, 0.9, "onnx", "s", [0.0, 1.0])],
        )
        # p4: no EXIF timestamp, identical scene -> Tier 3 low metadata confidence
        p4 = PhotoRecord(
            "p4.jpg", 103, 1, "h4", 2252, 4000, None, "none", None, None, 100.0,
            scene_emb=[0.90, 0.435, 0.0],
        )
        # p5: landscape orientation matching p1 visually -> MUST NOT MATCH portrait p1
        p5 = PhotoRecord(
            "p5.jpg", 104, 1, "h5", 4000, 2252, 1003.0, "exif", 47.6, -122.33, 120.0,
            scene_emb=[0.90, 0.435, 0.0],
            faces=[FaceRecord(0, 0.95, 0.3, 0.2, 0.7, 0.8, None, 100.0, 0.9, "onnx", "s", [1.0, 0.0])],
        )

        groups = cluster_photos([p1, p2, p3, p4, p5], self.cfg.clustering)
        self.assertEqual(len(groups), 1)
        grp_paths = {p.path for p in groups[0].photos}
        self.assertEqual(grp_paths, {"p1.jpg", "p2.jpg", "p4.jpg"})
        self.assertTrue(groups[0].low_metadata_confidence)

    def test_solo_photo_flags(self) -> None:
        edge_crop = PhotoRecord(
            "edge.jpg", 100, 1, "e1", 2252, 4000, 1000.0, "exif", None, None, 800.0,
            faces=[FaceRecord(0, 0.95, 0.0, 0.2, 0.4, 0.7, None, 700.0, 0.9, "heuristic")],
        )
        badges = flag_solo_photo(edge_crop, self.cfg.ranking)
        self.assertIn("Edge-Cropped", badges)

    def test_phase1_face_count_head_pose_and_multi_keeper(self) -> None:
        # 1) Different face counts stay in the SAME group for side-by-side review,
        #    with 1 KEEPER protected per distinct people count + count badges!
        one_kid = PhotoRecord(
            "one.jpg", 100, 1, "k1", 6720, 4480, 1000.0, "exif", None, None, 200.0,
            scene_emb=[1.0, 0.0],
            faces=[FaceRecord(0, 0.92, 0.3, 0.2, 0.5, 0.6, None, 80.0, 0.9, "heuristic", "s", [1.0, 0.0])],
        )
        two_kids = PhotoRecord(
            "two.jpg", 100, 1, "k2", 6720, 4480, 1002.0, "exif", None, None, 200.0,
            scene_emb=[1.0, 0.0],
            faces=[
                FaceRecord(0, 0.92, 0.2, 0.2, 0.4, 0.6, None, 80.0, 0.9, "heuristic", "s", [1.0, 0.0]),
                FaceRecord(1, 0.90, 0.55, 0.2, 0.75, 0.6, None, 80.0, 0.9, "heuristic", "s", [0.0, 1.0]),
            ],
        )
        grps = cluster_photos([one_kid, two_kids], self.cfg.clustering)
        self.assertEqual(len(grps), 1)
        fc_ranked = rank_group(grps[0].photos, self.cfg.ranking)
        self.assertTrue(all(r.is_keeper for r in fc_ranked))
        fc_badges = {r.photo.path: r.badges for r in fc_ranked}
        self.assertIn("1 Person", fc_badges["one.jpg"])
        self.assertIn("2 People", fc_badges["two.jpg"])

        # 2) Straight-on face beats head-down face; portrait bokeh (f/1.8) not flagged Blurry; multi-keeper keeps 2
        straight_lm = [[0.4, 0.4], [0.6, 0.4], [0.5, 0.52], [0.42, 0.62], [0.58, 0.62]]
        down_lm = [[0.4, 0.4], [0.6, 0.4], [0.5, 0.58], [0.42, 0.62], [0.58, 0.62]]  # pitch_ratio ~ 0.82
        p_a = PhotoRecord("a.jpg", 1, 1, "a", 6720, 4480, 1000.0, "exif", None, None, 120.0, f_number=1.8,
                          faces=[FaceRecord(0, 0.95, 0.35, 0.25, 0.65, 0.75, straight_lm, 60.0, 0.9, "heuristic")])
        p_b = PhotoRecord("b.jpg", 1, 1, "b", 6720, 4480, 1001.0, "exif", None, None, 125.0, f_number=1.8,
                          faces=[FaceRecord(0, 0.95, 0.35, 0.25, 0.65, 0.75, straight_lm, 62.0, 0.88, "heuristic")])
        p_c = PhotoRecord("c.jpg", 1, 1, "c", 6720, 4480, 1002.0, "exif", None, None, 120.0, f_number=1.8,
                          faces=[FaceRecord(0, 0.95, 0.35, 0.25, 0.65, 0.75, down_lm, 60.0, 0.85, "heuristic")])
        p_d = PhotoRecord("d.jpg", 1, 1, "d", 6720, 4480, 1003.0, "exif", None, None, 300.0, f_number=1.8,
                          faces=[FaceRecord(0, 0.95, 0.35, 0.25, 0.65, 0.75, straight_lm, 45.0, 0.80, "heuristic")])
        ranked = rank_group([p_a, p_b, p_c, p_d], self.cfg.ranking)
        by_n = {r.photo.path: r for r in ranked}
        self.assertIn("Head Down", by_n["c.jpg"].badges)
        self.assertNotIn("Blurry", by_n["a.jpg"].badges)
        keepers = [r.photo.path for r in ranked if r.is_keeper]
        self.assertEqual(len(keepers), 2)
        self.assertNotIn("c.jpg", keepers)

    def test_ranking_penalties_eyes_closed_and_edge_crop(self) -> None:
        good = PhotoRecord(
            "good.jpg", 100, 1, "h1", 4000, 3000, 1000.0, "exif", None, None, 120.0,
            faces=[FaceRecord(0, 0.95, 0.35, 0.25, 0.65, 0.75, None, 140.0, 0.92, "onnx")],
        )
        blink = PhotoRecord(
            "blink.jpg", 100, 1, "h2", 4000, 3000, 1001.0, "exif", None, None, 125.0,
            faces=[FaceRecord(0, 0.95, 0.35, 0.25, 0.65, 0.75, None, 145.0, 0.15, "onnx")],
        )
        cropped = PhotoRecord(
            "cropped.jpg", 100, 1, "h3", 4000, 3000, 1002.0, "exif", None, None, 125.0,
            faces=[FaceRecord(0, 0.95, 0.0, 0.0, 0.28, 0.32, None, 145.0, 0.92, "onnx")],
        )

        ranked = rank_group([blink, cropped, good], self.cfg.ranking)
        self.assertEqual(ranked[0].photo.path, "good.jpg")
        self.assertTrue(ranked[0].is_keeper)

        by_path = {r.photo.path: r for r in ranked}
        self.assertIn("Eyes Closed", by_path["blink.jpg"].badges)
        self.assertIn("Edge-Cropped", by_path["cropped.jpg"].badges)
        self.assertIn("Off-Center", by_path["cropped.jpg"].badges)

    def test_album_segmentation_and_tagging(self) -> None:
        # Home: Poway (32.96, -117.04) — casual home photos on two different days should be SKIPPED
        h1 = PhotoRecord("h1.jpg", 1, 1, "hh1", 100, 100, 1739741876.0, "exif", 32.975, -117.073, 50.0, scene_emb=[0.7, 0.71])
        h2 = PhotoRecord("h2.jpg", 1, 1, "hh2", 100, 100, 1756051776.0, "exif", 32.957, -117.066, 50.0, scene_emb=[0.7, 0.71])

        # Local outing: SeaWorld San Diego (~25 km from Poway, 4 photos) -> SeaWorld_Sep_2025
        sw_base = 1757000000.0
        sw = [
            PhotoRecord(f"sw{i}.jpg", 1, 1, f"sh{i}", 100, 100, sw_base + i * 300, "exif", 32.7648, -117.2263, 50.0, scene_emb=[0.5, 0.86])
            for i in range(4)
        ]

        # Multi-day trip: Manhattan (Sep 1) + NYC (Sep 2) -> merged into ONE New_York_Trip_Sep_2025
        ny1 = PhotoRecord("ny1.jpg", 1, 1, "n1", 100, 100, 1756728600.0, "exif", 40.7588, -73.9772, 50.0, scene_emb=[0.0, 1.0])
        ny2 = PhotoRecord("ny2.jpg", 1, 1, "n2", 100, 100, 1756807360.0, "exif", 40.6889, -74.0442, 50.0, scene_emb=[0.0, 1.0])

        # No-date photo -> skipped
        u1 = PhotoRecord("u1.jpg", 1, 1, "u1", 100, 100, None, "none", None, None, 50.0)

        # Neutral prompt matches home photos equally well -> prevents false "Birthday" tag!
        event_embs = {"Birthday": [1.0, 0.0]}
        neutral_embs = {"everyday_home": [0.7, 0.71]}
        self.cfg.albums.home_lat = 32.963
        self.cfg.albums.home_lon = -117.036
        self.cfg.albums.use_offline_reverse_geocode = False
        res = build_smart_album_plan(
            [h1, h2, *sw, ny1, ny2, u1],
            self.cfg.albums,
            event_text_embeddings=event_embs,
            neutral_text_embeddings=neutral_embs,
        )
        names = [a.folder_name for a in res.albums]
        self.assertEqual(len(res.albums), 2)
        self.assertTrue(any(n.startswith("SeaWorld_") for n in names), f"Expected SeaWorld outing, got {names}")
        # Without reverse_geocoder enabled in unit test, multi-city NY trip merges into 1 trip album of 2 photos
        trip_album = [a for a in res.albums if a.album_kind == "trip"][0]
        self.assertEqual(len(trip_album.photos), 2)
        skipped_names = {Path(s["path"]).name for s in res.skipped_photos}
        self.assertEqual(skipped_names, {"h1.jpg", "h2.jpg", "u1.jpg"})

    def test_album_ui_server_copy_and_undo(self) -> None:
        import threading
        import urllib.request
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            photos_dir = root / "photos"
            photos_dir.mkdir()
            p1 = photos_dir / "p1.jpg"
            p1.write_bytes(b"img1")
            plan_path = root / "albums_plan.json"
            plan = {
                "version": 1,
                "input_dir": str(photos_dir),
                "album_output_dir": str(photos_dir / "Albums"),
                "home_info": {"label": "Poway", "source": "config_coords", "radius_km": 10.0},
                "albums": [
                    {
                        "album_id": "album_0001",
                        "folder_name": "New_York_Trip_Sep_2025",
                        "album_kind": "trip",
                        "date_range_label": "2025-09-01 to 2025-09-02",
                        "enabled": True,
                        "photos": [{"path": str(p1), "size": 4}],
                    }
                ],
                "skipped_photos": [],
            }
            plan_path.write_text(json.dumps(plan), encoding="utf-8")

            server = create_album_server(plan_path, host="127.0.0.1", port=0)
            port = server.server_address[1]
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()
            try:
                html_body = opener.open(f"http://127.0.0.1:{port}/").read().decode("utf-8")
                self.assertIn("SnapSort", html_body)

                edited = [
                    {
                        "album_id": "album_0001",
                        "folder_name": "NYC_Renamed",
                        "album_kind": "trip",
                        "enabled": True,
                        "photos": [{"path": str(p1), "size": 4}],
                    }
                ]
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/apply",
                    data=json.dumps({"albums": edited, "mode": "copy"}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                res = json.loads(opener.open(req).read().decode("utf-8"))
                self.assertEqual(res["applied"], 1)
                copied = photos_dir / "Albums" / "NYC_Renamed" / "p1.jpg"
                self.assertTrue(copied.exists())
                self.assertTrue(p1.exists())

                undo_req = urllib.request.Request(f"http://127.0.0.1:{port}/api/undo", data=b"{}", method="POST")
                undo_res = json.loads(opener.open(undo_req).read().decode("utf-8"))
                self.assertEqual(undo_res["restored"], 1)
                self.assertFalse(copied.exists())
            finally:
                server.shutdown()
                server.server_close()

    def test_safe_apply_review_and_undo_and_report(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            photos_dir = root / "photos"
            photos_dir.mkdir()
            keeper = photos_dir / "keep.jpg"
            dup = photos_dir / "dup.jpg"
            keeper.write_bytes(b"keeper")
            dup.write_bytes(b"dup")

            plan = {
                "version": 1,
                "input_dir": str(photos_dir),
                "album_output_dir": str(photos_dir / "Albums"),
                "inference_status": {
                    "scene_mode": "fallback",
                    "scene_model_name": "fallback-v1",
                    "face_mode": "disabled",
                    "text_mode": "disabled",
                    "eye_mode": "none",
                },
                "summary": {"total_photos": 2, "total_groups": 1, "review_candidates": 1, "total_albums": 0},
                "groups": [
                    {
                        "group_id": "group_0001",
                        "low_metadata_confidence": False,
                        "match_tiers": ["tier1"],
                        "avg_scene_sim": 0.91,
                        "max_face_sim": None,
                        "photos": [
                            {
                                "path": str(keeper), "size": 6, "width": 100, "height": 100,
                                "sha256": "a", "capture_ts": 1000.0, "ts_source": "exif",
                                "score": 0.95, "is_keeper": True, "metrics": {"sharpness_full": 100.0, "face_count": 0}, "badges": [],
                            },
                            {
                                "path": str(dup), "size": 3, "width": 100, "height": 100,
                                "sha256": "b", "capture_ts": 1005.0, "ts_source": "exif",
                                "score": 0.55, "is_keeper": False, "metrics": {"sharpness_full": 40.0, "face_count": 0}, "badges": ["Blurry"],
                            },
                        ],
                    }
                ],
                "albums": [],
            }
            plan_path = root / "plan.json"
            plan_path.write_text(json.dumps(plan), encoding="utf-8")

            report_path = generate_html_report(plan, root / "report.html", embed_thumbnails=False)
            self.assertTrue(report_path.exists())
            self.assertIn("KEEPER", report_path.read_text(encoding="utf-8"))

            manifest_path = apply_plan(plan_path, mode="review")
            self.assertTrue(keeper.exists())
            self.assertFalse(dup.exists())
            moved = photos_dir / "_CleanupFolder" / "group_0001" / "dup.jpg"
            self.assertTrue(moved.exists())

            restored, skipped = undo_manifest(manifest_path)
            self.assertEqual((restored, skipped), (1, 0))
            self.assertTrue(dup.exists())
            self.assertFalse(moved.exists())

    def test_apply_selected_paths_and_ui_server_endpoints(self) -> None:
        import threading
        import urllib.request
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            photos_dir = root / "photos"
            photos_dir.mkdir()
            p1 = photos_dir / "a.jpg"
            p2 = photos_dir / "b.jpg"
            p1.write_bytes(b"aaa")
            p2.write_bytes(b"bbb")
            plan_path = root / "plan.json"
            plan = {
                "version": 1,
                "input_dir": str(photos_dir),
                "album_output_dir": str(photos_dir / "Albums"),
                "inference_status": {"scene_mode": "onnx", "scene_model_name": "m", "face_mode": "onnx", "text_mode": "onnx", "eye_mode": "none"},
                "summary": {"total_photos": 2, "total_groups": 1, "review_candidates": 1, "flagged_unique": 0, "total_albums": 0},
                "groups": [
                    {
                        "group_id": "group_0001",
                        "low_metadata_confidence": False,
                        "match_tiers": ["tier1"],
                        "avg_scene_sim": 0.95,
                        "max_face_sim": 0.9,
                        "photos": [
                            {"path": str(p1), "size": 3, "width": 100, "height": 100, "sha256": "1", "is_keeper": True, "score": 0.9, "metrics": {}, "badges": []},
                            {"path": str(p2), "size": 3, "width": 100, "height": 100, "sha256": "2", "is_keeper": False, "score": 0.7, "metrics": {}, "badges": []},
                        ],
                    }
                ],
                "flagged_unique": [],
                "albums": [],
            }
            plan_path.write_text(json.dumps(plan), encoding="utf-8")

            # Verify apply_selected_paths ignores paths not in the plan
            mf, applied, skipped = apply_selected_paths(plan_path, [str(p1), str(root / "outside.jpg")], mode="review")
            self.assertEqual((applied, skipped), (1, 1))
            self.assertFalse(p1.exists())
            undo_manifest(mf)
            self.assertTrue(p1.exists())

            server = create_server(plan_path, host="127.0.0.1", port=0)
            port = server.server_address[1]
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()
            try:
                html_body = opener.open(f"http://127.0.0.1:{port}/").read().decode("utf-8")
                self.assertIn("SnapSweep", html_body)

                state = json.loads(opener.open(f"http://127.0.0.1:{port}/api/state").read().decode("utf-8"))
                self.assertTrue(state["exists"][str(p2)])

                prog = json.loads(opener.open(f"http://127.0.0.1:{port}/api/progress").read().decode("utf-8"))
                self.assertEqual(prog["state"], "idle")

                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/apply",
                    data=json.dumps({"paths": [str(p2)], "mode": "review"}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                res = json.loads(opener.open(req).read().decode("utf-8"))
                self.assertEqual(res["applied"], 1)
                self.assertFalse(p2.exists())

                state_after1 = json.loads(opener.open(f"http://127.0.0.1:{port}/api/state").read().decode("utf-8"))
                self.assertEqual(state_after1["saved_bytes"], 3)
                self.assertEqual(state_after1["removed_count"], 1)
                self.assertEqual(state_after1["moved_review_count"], 1)

                # Second batch accumulates cumulative saved bytes and removed count
                req2 = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/apply",
                    data=json.dumps({"paths": [str(p1)], "mode": "review"}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                res2 = json.loads(opener.open(req2).read().decode("utf-8"))
                self.assertEqual(res2["applied"], 1)

                state_after2 = json.loads(opener.open(f"http://127.0.0.1:{port}/api/state").read().decode("utf-8"))
                self.assertEqual(state_after2["saved_bytes"], 6)
                self.assertEqual(state_after2["removed_count"], 2)
                self.assertEqual(state_after2["moved_review_count"], 2)

                # Undo restores last batch (p1), leaving p2 counted as saved
                undo_req = urllib.request.Request(f"http://127.0.0.1:{port}/api/undo", data=b"{}", method="POST")
                undo_res = json.loads(opener.open(undo_req).read().decode("utf-8"))
                self.assertEqual(undo_res["restored"], 1)
                self.assertTrue(p1.exists())
                state_after_undo = json.loads(opener.open(f"http://127.0.0.1:{port}/api/state").read().decode("utf-8"))
                self.assertEqual(state_after_undo["saved_bytes"], 3)
                self.assertEqual(state_after_undo["removed_count"], 1)
            finally:
                server.shutdown()
                server.server_close()


if __name__ == "__main__":
    unittest.main()
