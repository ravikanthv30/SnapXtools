from __future__ import annotations

import html
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .image_ops import create_thumbnail_data_uri


def _fmt_ts(ts: float | None, source: str) -> str:
    if ts is None:
        return "No date"
    dt = datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    return f"{dt} ({source})"


def _fmt_duration(sec: float | int | None) -> str:
    if sec is None:
        return ""
    s = float(sec)
    if s < 60.0:
        return f"{s:.1f}s"
    m = int(s // 60)
    r = int(round(s - m * 60))
    if m < 60:
        return f"{m}m {r}s"
    h = m // 60
    return f"{h}h {m % 60}m {r}s"


def _fmt_bytes(num_bytes: int) -> str:
    value = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024.0 or unit == "GB":
            return f"{value:.1f} {unit}" if unit != "B" else f"{int(value)} B"
        value /= 1024.0
    return f"{num_bytes} B"


def generate_html_report(plan: dict[str, Any], out_path: Path | str, embed_thumbnails: bool = True) -> Path:
    """Write a self-contained static HTML review report for grouped photos and optional albums."""
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    summary = plan.get("summary", {})
    status = plan.get("inference_status", {})
    groups = plan.get("groups", [])
    flagged_unique = plan.get("flagged_unique", [])

    parts: list[str] = [
        """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>SnapSweep — Dry-Run Review Report</title>
<style>
  :root {
    --bg: #0f1115;
    --panel: #171b22;
    --card: #1f2530;
    --border: #2c3545;
    --text: #e6edf3;
    --muted: #9aa6b8;
    --green: #2ea043;
    --amber: #d29922;
    --red: #f85149;
    --blue: #58a6ff;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; background: var(--bg); color: var(--text); padding: 24px; }
  h1, h2, h3 { margin: 0 0 10px 0; }
  .header { background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 18px 20px; margin-bottom: 20px; }
  .meta-grid { display: flex; flex-wrap: wrap; gap: 14px; margin-top: 10px; color: var(--muted); font-size: 14px; }
  .stats-row-label { font-size: 11px; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); margin: 14px 0 6px; font-weight: 700; }
  .stats-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 12px; }
  .stat-box { background: var(--card); border: 1px solid var(--border); border-radius: 8px; padding: 12px 14px; }
  .stat-box.processed { border: 2px solid var(--border); background: var(--card); grid-column: span 2; }
  .stat-box.savings { border: 2px solid var(--green); background: rgba(46,160,67,0.12); grid-column: span 2; }
  .stat-label { font-size: 11.5px; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); font-weight: 600; }
  .stat-value { font-size: 22px; font-weight: 700; margin-top: 3px; color: var(--text); }
  .stat-box.processed .stat-value { font-size: 32px; font-weight: 800; color: var(--text); }
  .stat-box.savings .stat-value { font-size: 32px; font-weight: 800; color: #56d364; }
  .stat-sub { font-size: 12px; color: var(--muted); margin-top: 2px; }
  @media (max-width: 640px) { .stat-box.processed, .stat-box.savings { grid-column: span 1; } }
  .pill { display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 12px; font-weight: 600; background: #263042; color: var(--text); margin-right: 4px; margin-top: 4px; }
  .pill.keeper { background: rgba(46,160,67,0.2); color: #56d364; border: 1px solid var(--green); }
  .pill.review { background: rgba(210,153,34,0.18); color: #e3b341; border: 1px solid var(--amber); }
  .pill.warn { background: rgba(248,81,73,0.18); color: #ff7b72; border: 1px solid var(--red); }
  .pill.info { background: rgba(88,166,255,0.18); color: #79c0ff; border: 1px solid var(--blue); }
  .group { background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 16px; margin-bottom: 18px; }
  .group-head { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 8px; margin-bottom: 12px; }
  .photos { display: grid; grid-template-columns: repeat(auto-fill, minmax(230px, 1fr)); gap: 14px; }
  .card { background: var(--card); border: 2px solid var(--border); border-radius: 8px; overflow: hidden; display: flex; flex-direction: column; }
  .card.keeper { border-color: var(--green); }
  .card img { width: 100%; height: 190px; object-fit: cover; background: #0a0c10; display: block; }
  .no-img { width: 100%; height: 190px; display: flex; align-items: center; justify-content: center; background: #0a0c10; color: var(--muted); font-size: 13px; }
  .card-body { padding: 10px; font-size: 12.5px; line-height: 1.45; }
  .fname { font-weight: 600; word-break: break-word; margin-bottom: 4px; }
  .dim { color: var(--muted); }
  .albums-table { width: 100%; border-collapse: collapse; margin-top: 10px; font-size: 14px; }
  .albums-table th, .albums-table td { border-bottom: 1px solid var(--border); text-align: left; padding: 8px 10px; }
  .albums-table th { color: var(--muted); font-weight: 600; }
  code { background: #0a0c10; padding: 2px 6px; border-radius: 4px; font-size: 12px; }
</style>
</head>
<body>
"""
    ]

    mode_banner = (
        f"Scene: <code>{html.escape(str(status.get('scene_mode')))} ({html.escape(str(status.get('scene_model_name')))})</code> · "
        f"Face: <code>{html.escape(str(status.get('face_mode')))}</code> · "
        f"Eye: <code>{html.escape(str(status.get('eye_mode')))}</code>"
    )
    in_groups_count = sum(len(g.get("photos", [])) for g in groups)
    total_photos = int(summary.get("total_photos", in_groups_count + len(flagged_unique)))
    excluded_count = int(summary.get("excluded_count", max(0, total_photos - in_groups_count)))
    grouped_bytes = int(
        summary.get(
            "grouped_bytes",
            sum(int(it.get("size", 0)) for g in groups for it in g.get("photos", [])),
        )
    )
    savings_bytes = int(
        summary.get(
            "potential_savings_bytes",
            sum(
                int(it.get("size", 0))
                for g in groups
                for it in g.get("photos", [])
                if not it.get("is_keeper")
            ),
        )
    )
    total_bytes = summary.get("total_bytes")
    total_size_txt = _fmt_bytes(int(total_bytes)) if total_bytes is not None else "n/a"
    savings_pct = (
        f"{(savings_bytes * 100.0 / int(total_bytes)):.1f}% of library"
        if total_bytes
        else f"{summary.get('review_candidates', 0)} duplicate photo(s)"
    )

    elapsed_txt = f" · took {_fmt_duration(summary['elapsed_sec'])}" if summary.get("elapsed_sec") is not None else ""
    parts.append(
        f"""
<div class="header">
  <h1>SnapSweep — Dry-Run Review Report</h1>
  <div class="dim">Input folder: <code>{html.escape(str(plan.get('input_dir', '')))}</code></div>
  <div class="stats-row-label">Library &amp; Grouping</div>
  <div class="stats-grid">
    <div class="stat-box processed">
      <div class="stat-label">Processed</div>
      <div class="stat-value">{total_size_txt}</div>
      <div class="stat-sub">{total_photos} photo(s) scanned{elapsed_txt}</div>
    </div>
    <div class="stat-box">
      <div class="stat-label">In Grouping</div>
      <div class="stat-value">{in_groups_count}</div>
      <div class="stat-sub">{summary.get('total_groups', 0)} group(s) · {_fmt_bytes(grouped_bytes)}</div>
    </div>
    <div class="stat-box">
      <div class="stat-label">Excluded (Unique)</div>
      <div class="stat-value">{excluded_count}</div>
      <div class="stat-sub">{summary.get('flagged_unique', 0)} flagged for review</div>
    </div>
  </div>
  <div class="stats-row-label">Pending Selection</div>
  <div class="stats-grid">
    <div class="stat-box savings">
      <div class="stat-label">Space You Can Save</div>
      <div class="stat-value">{_fmt_bytes(savings_bytes)}</div>
      <div class="stat-sub">{summary.get('review_candidates', 0)} duplicate photo(s) · {html.escape(savings_pct)}</div>
    </div>
  </div>
  <div class="meta-grid">{mode_banner}</div>
  <div class="dim" style="margin-top:10px;">
    Safe dry-run mode: no files were moved or deleted. To move non-keepers into <code>_CleanupFolder/</code>:<br/>
    <code>python SnapXtools/run.py apply --plan "{html.escape(str(dest.with_name('plan.json')))}" --mode review</code>
  </div>
</div>
"""
    )

    if status.get("scene_mode") == "fallback":
        parts.append(
            '<div class="group" style="border-color:var(--amber);">'
            '<strong>Fallback Mode Active:</strong> ONNX models were not loaded. '
            'Run <code>python SnapXtools/setup_models.py</code> for full CLIP scene similarity, '
            'YuNet/SFace face matching, and zero-shot album event tagging.'
            '</div>'
        )

    if not groups:
        parts.append('<div class="group">No similar photo groups found with current thresholds.</div>')

    for grp in groups:
        gid = html.escape(grp["group_id"])
        tiers = ", ".join(grp.get("match_tiers", []))
        sim_info = f"avg scene sim: {grp.get('avg_scene_sim', 0):.3f}"
        if grp.get("max_face_sim") is not None:
            sim_info += f" · max face sim: {grp['max_face_sim']:.3f}"
        low_conf_badge = (
            '<span class="pill warn">Low metadata confidence</span>'
            if grp.get("low_metadata_confidence")
            else ""
        )
        parts.append(
            f'<div class="group">'
            f'<div class="group-head">'
            f'<h3>{gid} ({len(grp.get("photos", []))} photos) {low_conf_badge}</h3>'
            f'<span class="dim">tiers: <code>{html.escape(tiers)}</code> · {html.escape(sim_info)}</span>'
            f'</div><div class="photos">'
        )

        for item in grp.get("photos", []):
            is_keeper = bool(item.get("is_keeper"))
            card_cls = "card keeper" if is_keeper else "card"
            rev_label = html.escape(str(item.get("review_label") or ("KEEPER" if is_keeper else "DUPLICATE")).upper())
            status_pill = (
                f'<span class="pill keeper">{rev_label}</span>'
                if is_keeper
                else f'<span class="pill review">{rev_label}</span>'
            )
            thumb_html = '<div class="no-img">No preview</div>'
            if embed_thumbnails:
                uri = create_thumbnail_data_uri(item["path"])
                if uri:
                    thumb_html = f'<img src="{uri}" alt="{html.escape(Path(item["path"]).name)}" loading="lazy" />'

            reason_pills = ""
            for badge in item.get("badges", []):
                cls = "pill warn" if badge in ("Eyes Closed", "Edge-Cropped", "Blurry Face", "Blurry") else "pill info"
                reason_pills += f'<span class="{cls}">{html.escape(badge)}</span>'

            metrics = item.get("metrics", {})
            eyes_txt = f"{metrics['eyes_open']:.2f}" if metrics.get("eyes_open") is not None else "n/a"
            face_cnt = metrics.get("face_count", 0)
            parts.append(
                f'<div class="{card_cls}">'
                f'{thumb_html}'
                f'<div class="card-body">'
                f'<div class="fname">{html.escape(Path(item["path"]).name)}</div>'
                f'<div>{status_pill} <strong>Score: {item.get("score", 0):.3f}</strong></div>'
                f'<div>{reason_pills}</div>'
                f'<div class="dim" style="margin-top:6px;">'
                f'{item.get("width", 0)}×{item.get("height", 0)} · {_fmt_bytes(item.get("size", 0))}<br/>'
                f'sharp: {metrics.get("sharpness_full", 0)} · faces: {face_cnt} · eyes: {eyes_txt}<br/>'
                f'{html.escape(_fmt_ts(item.get("capture_ts"), item.get("ts_source", "none")))}'
                f'</div>'
                f'</div></div>'
            )

        parts.append("</div></div>")

    if flagged_unique:
        parts.append(
            '<div class="group">'
            f'<div class="group-head"><h2>Unique Photos Flagged for Quality Review ({len(flagged_unique)})</h2>'
            '<span class="dim">Not duplicates — NOT moved by <code>apply --mode review</code></span></div>'
            '<div class="photos">'
        )
        for item in flagged_unique:
            thumb_html = '<div class="no-img">No preview</div>'
            if embed_thumbnails:
                uri = create_thumbnail_data_uri(item["path"])
                if uri:
                    thumb_html = f'<img src="{uri}" alt="{html.escape(Path(item["path"]).name)}" loading="lazy" />'
            reason_pills = "".join(
                f'<span class="pill warn">{html.escape(b)}</span>' for b in item.get("badges", [])
            )
            metrics = item.get("metrics", {})
            parts.append(
                f'<div class="card">'
                f'{thumb_html}'
                f'<div class="card-body">'
                f'<div class="fname">{html.escape(Path(item["path"]).name)}</div>'
                f'<div><span class="pill info">UNIQUE — REVIEW</span></div>'
                f'<div>{reason_pills}</div>'
                f'<div class="dim" style="margin-top:6px;">'
                f'{item.get("width", 0)}×{item.get("height", 0)} · {_fmt_bytes(item.get("size", 0))}<br/>'
                f'sharp: {metrics.get("sharpness_full", 0)} · faces: {metrics.get("face_count", 0)}<br/>'
                f'{html.escape(_fmt_ts(item.get("capture_ts"), item.get("ts_source", "none")))}'
                f'</div></div></div>'
            )
        parts.append("</div></div>")

    parts.append("</body></html>")
    dest.write_text("\n".join(parts), encoding="utf-8")
    return dest
