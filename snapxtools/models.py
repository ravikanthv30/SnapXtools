from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .cache import FaceRecord
from .config import AppConfig
from .image_ops import align_face_5pt, crop_normalized_box, tenengrad_sharpness

log = logging.getLogger(__name__)


def _l2_normalize(vec: Any) -> list[float]:
    import numpy as np

    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if norm > 1e-12:
        arr = arr / norm
    return arr.tolist()


def _create_session(model_path: Path, providers: list[str]) -> Any:
    import onnxruntime as ort  # type: ignore[import-not-found]

    sess_opts = ort.SessionOptions()
    sess_opts.log_severity_level = 3  # ERROR only (suppresses harmless initializer warnings from SFace)
    sess_opts.inter_op_num_threads = 1
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    # Prevent CPU busy-wait spinlocks between small-batch ONNX layers on Windows/hybrid CPUs
    sess_opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    sess_opts.add_session_config_entry("session.inter_op.allow_spinning", "0")
    available = ort.get_available_providers()
    chosen = [p for p in providers if p in available] or ["CPUExecutionProvider"]
    return ort.InferenceSession(str(model_path), sess_options=sess_opts, providers=chosen)


def _nms_xyxy(boxes: Any, scores: Any, iou_threshold: float) -> list[int]:
    import numpy as np

    if len(boxes) == 0:
        return []
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]

    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        denom = areas[i] + areas[order[1:]] - inter
        iou = np.where(denom > 0, inter / denom, 0.0)
        inds = np.where(iou <= iou_threshold)[0]
        order = order[inds + 1]
    return keep


def _fallback_scene_descriptor(rgb_image: Any) -> list[float]:
    """Deterministic pure-NumPy descriptor used only when --allow-fallback is set and ONNX models are absent."""
    import numpy as np
    from PIL import Image

    small = rgb_image.resize((16, 16), Image.Resampling.BILINEAR)
    arr = np.asarray(small, dtype=np.float32) / 255.0

    # Color spatial grid (8x8 RGB) + coarse gradient + per-channel histogram
    grid8 = np.asarray(rgb_image.resize((8, 8), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    gx = (gray[:, 1:] - gray[:, :-1]).reshape(-1)
    gy = (gray[1:, :] - gray[:-1, :]).reshape(-1)

    hists = []
    for ch in range(3):
        hist, _ = np.histogram(arr[:, :, ch], bins=16, range=(0.0, 1.0))
        hists.append(hist.astype(np.float32) / max(1.0, float(arr.shape[0] * arr.shape[1])))

    vec = np.concatenate([grid8.reshape(-1), gx[:64], gy[:64], *hists])
    return _l2_normalize(vec)


def _heuristic_eye_open_score(rgb_image: Any, landmarks_px: list[list[float]], face_w: float) -> float | None:
    """Conservative approximation for eye openness when no dedicated eye_state.onnx is supplied.

    Returns None when eye regions look uniformly dark (likely sunglasses / heavy shadow occlusion)
    so sunglasses are not falsely flagged as closed eyes.
    """
    import numpy as np

    if len(landmarks_px) < 2 or face_w < 30.0:
        return None

    w, h = rgb_image.size
    crop_half_w = max(6.0, face_w * 0.12)
    crop_half_h = max(4.0, face_w * 0.08)

    scores: list[float] = []
    dark_uniform_eyes = 0
    for ex, ey in landmarks_px[:2]:
        x1 = max(0, int(round(ex - crop_half_w)))
        y1 = max(0, int(round(ey - crop_half_h)))
        x2 = min(w, int(round(ex + crop_half_w)))
        y2 = min(h, int(round(ey + crop_half_h)))
        if x2 - x1 < 8 or y2 - y1 < 6:
            continue
        crop = rgb_image.crop((x1, y1, x2, y2)).convert("L")
        arr = np.asarray(crop, dtype=np.float32) / 255.0
        mean_val = float(arr.mean())
        std = float(arr.std())
        p90 = float(np.percentile(arr, 90))
        p10 = float(np.percentile(arr, 10))
        contrast = p90 - p10
        # Likely sunglasses / dark occlusion: very dark AND low internal texture
        if mean_val < 0.22 and std < 0.09:
            dark_uniform_eyes += 1
            continue
        raw = 0.55 * min(1.0, std / 0.16) + 0.45 * min(1.0, contrast / 0.48)
        scores.append(max(0.0, min(1.0, raw)))

    if dark_uniform_eyes == 2 or not scores:
        return None
    return float(sum(scores) / len(scores))


@dataclass
class InferenceStatus:
    scene_mode: str  # 'onnx' | 'fallback'
    scene_model_name: str
    face_mode: str  # 'onnx' | 'disabled'
    face_model_name: str | None
    text_mode: str  # 'onnx' | 'disabled'
    eye_mode: str  # 'onnx' | 'heuristic' | 'none'


class ModelBundle:
    """Loads local ONNX Runtime sessions once and performs all image/face/text inference."""

    def __init__(self, cfg: AppConfig, allow_fallback: bool = False) -> None:
        self.cfg = cfg
        self.allow_fallback = allow_fallback
        self.models_dir = cfg.models_dir

        self._clip_vision_sess: Any = None
        self._clip_text_sess: Any = None
        self._clip_tokenizer: Any = None
        self._face_det_sess: Any = None
        self._face_emb_sess: Any = None
        self._eye_sess: Any = None

        self.status = self._init_sessions()

    def _init_sessions(self) -> InferenceStatus:
        cv_cfg = self.cfg.models.get("clip_vision", {})
        ct_cfg = self.cfg.models.get("clip_text", {})
        fd_cfg = self.cfg.models.get("face_detector", {})
        fe_cfg = self.cfg.models.get("face_embedder", {})
        eye_cfg = self.cfg.models.get("eye_state", {})

        cv_path = self.models_dir / cv_cfg.get("file", "vision_model_quantized.onnx")
        ct_path = self.models_dir / ct_cfg.get("file", "text_model_quantized.onnx")
        tok_path = self.models_dir / ct_cfg.get("tokenizer_file", "tokenizer.json")
        fd_path = self.models_dir / fd_cfg.get("file", "face_detection_yunet_2023mar.onnx")
        fe_path = self.models_dir / fe_cfg.get("file", "face_recognition_sface_2021dec.onnx")
        eye_path = self.models_dir / eye_cfg.get("file", "eye_state.onnx")

        has_ort = True
        try:
            import onnxruntime  # noqa: F401
        except Exception:
            has_ort = False

        if not has_ort and not self.allow_fallback:
            raise RuntimeError(
                "onnxruntime is not installed. Run `pip install -r requirements.txt` "
                "or re-run with `--allow-fallback` for a quick metadata/fallback test."
            )

        # Scene model (CLIP vision ONNX)
        if has_ort and cv_path.exists():
            self._clip_vision_sess = _create_session(cv_path, self.cfg.providers)
            scene_mode = "onnx"
            scene_model_name = cv_cfg.get("name", cv_path.stem)
        elif self.allow_fallback:
            scene_mode = "fallback"
            scene_model_name = "fallback-color-grad-v1"
            log.warning("CLIP vision ONNX not found at %s — using fallback descriptor.", cv_path)
        else:
            raise RuntimeError(
                f"CLIP vision ONNX model missing: {cv_path}\n"
                "Run `python SnapXtools/setup_models.py` first, or pass `--allow-fallback`."
            )

        # Text model (optional, powers zero-shot album event tagging)
        text_mode = "disabled"
        if has_ort and ct_path.exists() and tok_path.exists():
            try:
                from tokenizers import Tokenizer  # type: ignore[import-not-found]

                self._clip_text_sess = _create_session(ct_path, self.cfg.providers)
                tok = Tokenizer.from_file(str(tok_path))
                if not hasattr(tok, "encode") and hasattr(tok, "compile"):
                    tok = tok.compile()
                self._clip_tokenizer = tok
                text_mode = "onnx"
            except Exception as exc:
                log.warning("Could not load CLIP text model/tokenizer (%s); album tags disabled.", exc)

        # Face detector + embedder (YuNet + SFace/ArcFace)
        face_mode = "disabled"
        face_model_name: str | None = None
        if has_ort and fd_path.exists() and fe_path.exists():
            self._face_det_sess = _create_session(fd_path, self.cfg.providers)
            self._face_emb_sess = _create_session(fe_path, self.cfg.providers)
            face_mode = "onnx"
            face_model_name = fe_cfg.get("name", fe_path.stem)
        elif not self.allow_fallback:
            raise RuntimeError(
                f"Face ONNX models missing ({fd_path} / {fe_path}).\n"
                "Run `python SnapXtools/setup_models.py` first, or pass `--allow-fallback`."
            )
        else:
            log.warning("Face ONNX models missing — face matching disabled in fallback mode.")

        # Optional eye-state ONNX model
        eye_mode = "none"
        if has_ort and eye_path.exists():
            self._eye_sess = _create_session(eye_path, self.cfg.providers)
            eye_mode = "onnx"
        elif eye_cfg.get("use_heuristic_when_missing", False):
            eye_mode = "heuristic"

        return InferenceStatus(
            scene_mode=scene_mode,
            scene_model_name=scene_model_name,
            face_mode=face_mode,
            face_model_name=face_model_name,
            text_mode=text_mode,
            eye_mode=eye_mode,
        )

    def encode_scene(self, rgb_image: Any) -> list[float]:
        if self._clip_vision_sess is None:
            return _fallback_scene_descriptor(rgb_image)

        import numpy as np
        from PIL import Image

        cv_cfg = self.cfg.models.get("clip_vision", {})
        size = int(cv_cfg.get("input_size", 224))
        mean = np.array(cv_cfg.get("mean", [0.48145466, 0.4578275, 0.40821073]), dtype=np.float32)
        std = np.array(cv_cfg.get("std", [0.26862954, 0.26130258, 0.27577711]), dtype=np.float32)

        # Center-crop resize preserves aspect better for scenes/portraits
        w, h = rgb_image.size
        short = min(w, h)
        left = (w - short) // 2
        top = (h - short) // 2
        cropped = rgb_image.crop((left, top, left + short, top + short)).resize(
            (size, size), Image.Resampling.BICUBIC
        )
        arr = (np.asarray(cropped, dtype=np.float32) / 255.0 - mean) / std
        tensor = np.transpose(arr, (2, 0, 1))[None, ...]

        input_name = self._clip_vision_sess.get_inputs()[0].name
        outputs = self._clip_vision_sess.run(None, {input_name: tensor})
        output_names = [o.name for o in self._clip_vision_sess.get_outputs()]
        if "image_embeds" in output_names:
            vec = outputs[output_names.index("image_embeds")][0]
        else:
            vec = outputs[0][0]
        return _l2_normalize(vec)

    def encode_text(self, prompt: str) -> list[float] | None:
        if self._clip_text_sess is None or self._clip_tokenizer is None:
            return None
        import numpy as np

        ct_cfg = self.cfg.models.get("clip_text", {})
        ctx_len = int(ct_cfg.get("context_length", 77))
        encoded = self._clip_tokenizer.encode(prompt)
        ids = list(encoded.ids)[:ctx_len]
        mask = [1] * len(ids)
        while len(ids) < ctx_len:
            ids.append(0)
            mask.append(0)

        input_ids = np.array([ids], dtype=np.int64)
        attention_mask = np.array([mask], dtype=np.int64)
        inputs: dict[str, Any] = {}
        for inp in self._clip_text_sess.get_inputs():
            if "mask" in inp.name:
                inputs[inp.name] = attention_mask
            else:
                inputs[inp.name] = input_ids

        outputs = self._clip_text_sess.run(None, inputs)
        output_names = [o.name for o in self._clip_text_sess.get_outputs()]
        if "text_embeds" in output_names:
            vec = outputs[output_names.index("text_embeds")][0]
        else:
            vec = outputs[0][0]
        return _l2_normalize(vec)

    def _run_yunet_on_image(self, rgb_image: Any, input_size: int, score_thr: float) -> tuple[Any, Any, Any]:
        import numpy as np
        from PIL import Image

        orig_w, orig_h = rgb_image.size
        scale = min(input_size / max(1, orig_w), input_size / max(1, orig_h))
        new_w = max(1, int(round(orig_w * scale)))
        new_h = max(1, int(round(orig_h * scale)))

        resized = rgb_image.resize((new_w, new_h), Image.Resampling.BILINEAR)
        canvas = Image.new("RGB", (input_size, input_size), (0, 0, 0))
        canvas.paste(resized, (0, 0))

        # YuNet expects BGR float32 [0, 255] NCHW
        bgr = np.asarray(canvas, dtype=np.float32)[:, :, ::-1]
        tensor = np.transpose(bgr, (2, 0, 1))[None, ...]

        inp_name = self._face_det_sess.get_inputs()[0].name
        raw_outs = self._face_det_sess.run(None, {inp_name: tensor})
        out_names = [o.name for o in self._face_det_sess.get_outputs()]
        out_map = dict(zip(out_names, raw_outs))

        boxes_list = []
        scores_list = []
        kps_list = []

        for stride in (8, 16, 32):
            cls_t = out_map.get(f"cls_{stride}")
            obj_t = out_map.get(f"obj_{stride}")
            bbox_t = out_map.get(f"bbox_{stride}")
            kps_t = out_map.get(f"kps_{stride}")
            if cls_t is None or obj_t is None or bbox_t is None or kps_t is None:
                continue

            cls_arr = np.clip(cls_t.reshape(-1), 0.0, 1.0)
            obj_arr = np.clip(obj_t.reshape(-1), 0.0, 1.0)
            det_scores = np.sqrt(cls_arr * obj_arr)

            keep_mask = det_scores >= score_thr
            if not np.any(keep_mask):
                continue

            cols = input_size // stride
            rows = input_size // stride
            grid_y, grid_x = np.meshgrid(np.arange(rows), np.arange(cols), indexing="ij")
            grid_x = grid_x.reshape(-1)
            grid_y = grid_y.reshape(-1)

            bboxes = bbox_t.reshape(-1, 4)[keep_mask]
            kps = kps_t.reshape(-1, 10)[keep_mask]
            gx = grid_x[keep_mask]
            gy = grid_y[keep_mask]
            sc = det_scores[keep_mask]

            cx = (gx + bboxes[:, 0]) * stride
            cy = (gy + bboxes[:, 1]) * stride
            bw = np.exp(bboxes[:, 2]) * stride
            bh = np.exp(bboxes[:, 3]) * stride

            x1 = (cx - 0.5 * bw) / scale
            y1 = (cy - 0.5 * bh) / scale
            x2 = (cx + 0.5 * bw) / scale
            y2 = (cy + 0.5 * bh) / scale

            decoded_boxes = np.stack([x1, y1, x2, y2], axis=1)
            decoded_kps = np.empty_like(kps)
            for k in range(5):
                decoded_kps[:, 2 * k] = (gx + kps[:, 2 * k]) * stride / scale
                decoded_kps[:, 2 * k + 1] = (gy + kps[:, 2 * k + 1]) * stride / scale

            boxes_list.append(decoded_boxes)
            scores_list.append(sc)
            kps_list.append(decoded_kps)

        if not boxes_list:
            return None, None, None
        return (
            np.concatenate(boxes_list, axis=0),
            np.concatenate(scores_list, axis=0),
            np.concatenate(kps_list, axis=0),
        )

    def detect_and_embed_faces(self, rgb_image: Any) -> list[FaceRecord]:
        if self._face_det_sess is None or self._face_emb_sess is None:
            return []
        import numpy as np

        fd_cfg = self.cfg.models.get("face_detector", {})
        input_size = int(fd_cfg.get("input_size", 640))
        score_thr = float(fd_cfg.get("score_threshold", 0.48))
        nms_thr = float(fd_cfg.get("nms_threshold", 0.35))
        tile_high_res = bool(fd_cfg.get("tile_high_res", True))
        tile_min_side = int(fd_cfg.get("tile_min_side_px", 2400))

        orig_w, orig_h = rgb_image.size
        boxes_acc = []
        scores_acc = []
        kps_acc = []

        b0, s0, k0 = self._run_yunet_on_image(rgb_image, input_size, score_thr)
        max_area_ratio = 0.0
        if b0 is not None:
            boxes_acc.append(b0)
            scores_acc.append(s0)
            kps_acc.append(k0)
            areas = np.maximum(0.0, b0[:, 2] - b0[:, 0]) * np.maximum(0.0, b0[:, 3] - b0[:, 1])
            max_area_ratio = float(areas.max()) / max(1.0, float(orig_w * orig_h))

        # High-res DSLR rescue pass: 2x2 overlapping tiles (~1.7x more detail for small/wide faces)
        if tile_high_res and max(orig_w, orig_h) >= tile_min_side and (b0 is None or max_area_ratio < 0.025):
            tw = int(round(orig_w * 0.60))
            th = int(round(orig_h * 0.60))
            xs = [0, max(0, orig_w - tw)]
            ys = [0, max(0, orig_h - th)]
            for ox in xs:
                for oy in ys:
                    tile = rgb_image.crop((ox, oy, ox + tw, oy + th))
                    bt, st, kt = self._run_yunet_on_image(tile, input_size, score_thr)
                    if bt is None:
                        continue
                    bt = bt.copy()
                    kt = kt.copy()
                    bt[:, [0, 2]] += ox
                    bt[:, [1, 3]] += oy
                    for k in range(5):
                        kt[:, 2 * k] += ox
                        kt[:, 2 * k + 1] += oy
                    boxes_acc.append(bt)
                    scores_acc.append(st)
                    kps_acc.append(kt)

        if not boxes_acc:
            return []

        all_boxes = np.concatenate(boxes_acc, axis=0)
        all_scores = np.concatenate(scores_acc, axis=0)
        all_kps = np.concatenate(kps_acc, axis=0)

        keep_idxs = _nms_xyxy(all_boxes, all_scores, nms_thr)
        records: list[FaceRecord] = []

        for out_idx, i in enumerate(keep_idxs):
            bx1 = float(max(0.0, min(orig_w, all_boxes[i, 0])))
            by1 = float(max(0.0, min(orig_h, all_boxes[i, 1])))
            bx2 = float(max(0.0, min(orig_w, all_boxes[i, 2])))
            by2 = float(max(0.0, min(orig_h, all_boxes[i, 3])))
            if bx2 - bx1 < 18.0 or by2 - by1 < 18.0:
                continue

            nx1, ny1, nx2, ny2 = bx1 / orig_w, by1 / orig_h, bx2 / orig_w, by2 / orig_h
            lm_px = [[float(all_kps[i, 2 * k]), float(all_kps[i, 2 * k + 1])] for k in range(5)]
            lm_norm = [[p[0] / orig_w, p[1] / orig_h] for p in lm_px]

            # Align once and compute BOTH embedding + robust eye-band Tenengrad sharpness
            aligned = align_face_5pt(rgb_image, lm_px, output_size=112)
            eye_band = aligned.crop((18, 32, 94, 70))
            sharp = tenengrad_sharpness(eye_band)

            emb = self._embed_from_aligned(aligned)
            eyes_score, eye_source = self._score_eyes(rgb_image, lm_px, bx2 - bx1)

            records.append(
                FaceRecord(
                    face_index=out_idx,
                    det_score=float(all_scores[i]),
                    x1=nx1,
                    y1=ny1,
                    x2=nx2,
                    y2=ny2,
                    landmarks=lm_norm,
                    sharpness=sharp,
                    eyes_open_score=eyes_score,
                    eye_source=eye_source,
                    emb_model=self.status.face_model_name,
                    emb=emb,
                )
            )

        # Sort largest face first
        records.sort(key=lambda f: f.area, reverse=True)
        for idx, rec in enumerate(records):
            rec.face_index = idx
        return records

    def _embed_from_aligned(self, aligned: Any) -> list[float]:
        import numpy as np
        from PIL import Image

        fe_cfg = self.cfg.models.get("face_embedder", {})
        out_size = int(fe_cfg.get("input_size", 112))
        norm_mode = str(fe_cfg.get("norm_mode", "bgr_255"))

        img = aligned if aligned.size == (out_size, out_size) else aligned.resize((out_size, out_size), Image.Resampling.BILINEAR)
        arr = np.asarray(img, dtype=np.float32)

        if norm_mode == "bgr_255":
            arr = arr[:, :, ::-1]
        elif norm_mode == "rgb_arcface":
            arr = (arr - 127.5) / 128.0
        elif norm_mode == "bgr_arcface":
            arr = (arr[:, :, ::-1] - 127.5) / 128.0

        tensor = np.transpose(arr, (2, 0, 1))[None, ...]
        inp_name = self._face_emb_sess.get_inputs()[0].name
        out = self._face_emb_sess.run(None, {inp_name: tensor})[0][0]
        return _l2_normalize(out)

    def _embed_aligned_face(self, rgb_image: Any, landmarks_px: list[list[float]]) -> list[float]:
        fe_cfg = self.cfg.models.get("face_embedder", {})
        out_size = int(fe_cfg.get("input_size", 112))
        return self._embed_from_aligned(align_face_5pt(rgb_image, landmarks_px, output_size=out_size))

    def _score_eyes(
        self, rgb_image: Any, landmarks_px: list[list[float]], face_w: float
    ) -> tuple[float | None, str]:
        if self._eye_sess is not None:
            return self._score_eyes_onnx(rgb_image, landmarks_px, face_w), "onnx"
        if self.status.eye_mode == "heuristic":
            score = _heuristic_eye_open_score(rgb_image, landmarks_px, face_w)
            return (score, "heuristic") if score is not None else (None, "occluded")
        return None, "none"

    def _score_eyes_onnx(self, rgb_image: Any, landmarks_px: list[list[float]], face_w: float) -> float:
        import numpy as np
        from PIL import Image

        eye_cfg = self.cfg.models.get("eye_state", {})
        size = int(eye_cfg.get("input_size", 32))
        w, h = rgb_image.size
        half_w = max(8.0, face_w * 0.14)
        half_h = max(6.0, face_w * 0.11)
        inp_name = self._eye_sess.get_inputs()[0].name

        probs: list[float] = []
        for ex, ey in landmarks_px[:2]:
            x1 = max(0, int(round(ex - half_w)))
            y1 = max(0, int(round(ey - half_h)))
            x2 = min(w, int(round(ex + half_w)))
            y2 = min(h, int(round(ey + half_h)))
            if x2 - x1 < 8 or y2 - y1 < 6:
                continue
            crop = rgb_image.crop((x1, y1, x2, y2)).convert("L").resize((size, size), Image.Resampling.BILINEAR)
            arr = np.asarray(crop, dtype=np.float32) / 255.0
            tensor = arr[None, None, :, :]
            out = self._eye_sess.run(None, {inp_name: tensor})[0].reshape(-1)
            if out.size >= 2:
                # Softmax [closed, open]
                exps = np.exp(out - np.max(out))
                probs.append(float(exps[1] / np.sum(exps)))
            elif out.size == 1:
                val = float(out[0])
                probs.append(val if 0.0 <= val <= 1.0 else float(1.0 / (1.0 + np.exp(-val))))

        return float(sum(probs) / len(probs)) if probs else 0.7
