"""Interactive localhost review UI matching the static HTML report design."""

from __future__ import annotations

import json
import threading
import urllib.parse
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from pathlib import Path
from typing import Any

from .image_ops import _ensure_heif_support
from .platform_utils import browse_folder_dialog, default_photo_dir
from .safe_actions import apply_selected_paths, undo_manifest

_UI_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>SnapSweep — Interactive Review</title>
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
  body { margin: 0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; background: var(--bg); color: var(--text); padding: 16px 24px 48px; }
  h1, h2, h3 { margin: 0 0 8px 0; }
  .toolbar {
    position: sticky; top: 0; z-index: 50;
    background: rgba(23,27,34,0.96); backdrop-filter: blur(8px);
    border: 1px solid var(--border); border-radius: 10px;
    padding: 12px 16px; margin-bottom: 18px;
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px;
    box-shadow: 0 6px 20px rgba(0,0,0,0.45);
  }
  .btn-row { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }
  button {
    cursor: pointer; border: 1px solid var(--border); background: #263042; color: var(--text);
    padding: 7px 12px; border-radius: 6px; font-size: 13px; font-weight: 600;
  }
  button:hover:not(:disabled) { filter: brightness(1.15); }
  button:disabled { opacity: 0.45; cursor: not-allowed; }
  button.primary { background: rgba(210,153,34,0.22); border-color: var(--amber); color: #f0c969; }
  button.danger { background: rgba(248,81,73,0.22); border-color: var(--red); color: #ff8e88; }
  button.undo { background: rgba(88,166,255,0.18); border-color: var(--blue); color: #79c0ff; }
  .status-bar { font-size: 13px; color: var(--muted); }
  .banner {
    display: none; padding: 10px 14px; border-radius: 8px; margin-bottom: 16px;
    border: 1px solid var(--blue); background: rgba(88,166,255,0.14); font-size: 13.5px;
  }
  .banner.ok { border-color: var(--green); background: rgba(46,160,67,0.16); color: #a7f3b6; }
  .banner.err { border-color: var(--red); background: rgba(248,81,73,0.16); color: #ffb3ae; }
  .header { background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 18px 20px; margin-bottom: 20px; }
  .folder-bar { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-top: 12px; }
  .folder-input {
    flex: 1; min-width: 260px; background: #0a0c10; color: var(--text);
    border: 1px solid var(--border); border-radius: 6px; padding: 7px 10px; font-size: 13px;
  }
  .progress-panel {
    display: none; margin-top: 12px; padding: 12px 14px; border-radius: 8px;
    border: 1px solid var(--blue); background: rgba(88,166,255,0.10);
  }
  .progress-panel.open { display: block; }
  .progress-top { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 8px; font-size: 13px; margin-bottom: 8px; }
  .progress-track { width: 100%; height: 10px; background: #0a0c10; border-radius: 999px; overflow: hidden; border: 1px solid var(--border); }
  .progress-fill { height: 100%; width: 0%; background: linear-gradient(90deg, var(--blue), var(--green)); transition: width 0.25s ease; }
  .progress-sub { display: flex; flex-wrap: wrap; gap: 12px; font-size: 12px; color: var(--muted); margin-top: 6px; }
  .meta-grid { display: flex; flex-wrap: wrap; gap: 14px; margin-top: 10px; color: var(--muted); font-size: 14px; }
  .stats-row-label { font-size: 11px; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); margin: 14px 0 6px; font-weight: 700; }
  .stats-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(175px, 1fr)); gap: 12px; }
  .stat-box { background: var(--card); border: 1px solid var(--border); border-radius: 8px; padding: 12px 14px; }
  .stat-box.processed { border: 2px solid var(--border); background: var(--card); grid-column: span 2; }
  .stat-box.savings { border: 2px solid var(--green); background: rgba(46,160,67,0.12); grid-column: span 2; }
  .stat-box.saved-done { border: 2px solid var(--blue); background: rgba(88,166,255,0.12); grid-column: span 2; }
  .stat-label { font-size: 11.5px; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); font-weight: 600; }
  .stat-value { font-size: 22px; font-weight: 700; margin-top: 3px; color: var(--text); }
  .stat-box.processed .stat-value { font-size: 32px; font-weight: 800; color: var(--text); }
  .stat-box.savings .stat-value { font-size: 34px; font-weight: 800; color: #56d364; }
  .stat-box.saved-done .stat-value { font-size: 34px; font-weight: 800; color: #79c0ff; }
  .stat-sub { font-size: 12px; color: var(--muted); margin-top: 2px; }
  @media (max-width: 640px) { .stat-box.processed, .stat-box.savings, .stat-box.saved-done { grid-column: span 1; } }
  .pill { display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 12px; font-weight: 600; background: #263042; color: var(--text); margin-right: 4px; margin-top: 4px; }
  .pill.keeper { background: rgba(46,160,67,0.2); color: #56d364; border: 1px solid var(--green); }
  .pill.review { background: rgba(210,153,34,0.18); color: #e3b341; border: 1px solid var(--amber); }
  .pill.warn { background: rgba(248,81,73,0.18); color: #ff7b72; border: 1px solid var(--red); }
  .pill.info { background: rgba(88,166,255,0.18); color: #79c0ff; border: 1px solid var(--blue); }
  .group { background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 16px; margin-bottom: 18px; }
  .group-head { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 8px; margin-bottom: 12px; }
  .photos { display: grid; grid-template-columns: repeat(auto-fill, minmax(235px, 1fr)); gap: 14px; }
  .card {
    background: var(--card); border: 2px solid var(--border); border-radius: 8px;
    overflow: hidden; display: flex; flex-direction: column; position: relative; transition: border-color 0.12s;
  }
  .card.keeper { border-color: var(--green); }
  .card.selected { border-color: var(--amber); box-shadow: 0 0 0 1px rgba(210,153,34,0.45); }
  .card.missing { opacity: 0.42; filter: grayscale(0.75); }
  .card-top {
    position: absolute; top: 8px; left: 8px; right: 8px; z-index: 2;
    display: flex; justify-content: space-between; align-items: center; pointer-events: none;
  }
  .chk-wrap {
    pointer-events: auto; display: inline-flex; align-items: center; gap: 6px;
    background: rgba(15,17,21,0.82); padding: 4px 8px; border-radius: 6px;
    border: 1px solid var(--border); font-size: 12px; font-weight: 600; cursor: pointer;
  }
  .chk-wrap input { width: 15px; height: 15px; cursor: pointer; accent-color: var(--amber); }
  .card img { width: 100%; height: 195px; object-fit: cover; background: #0a0c10; display: block; cursor: pointer; }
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
  <div class="toolbar">
    <div class="btn-row">
      <strong id="selCount">0 selected</strong>
      <button id="btnSelectDup">Select All Duplicates</button>
      <button id="btnSelectUnique">Select Flagged Unique</button>
      <button id="btnSelectNone">Select None</button>
    </div>
    <div class="btn-row">
      <button id="btnMoveReview" class="primary">Move Selected to _CleanupFolder/</button>
      <button id="btnTrash" class="danger">Send to Recycle Bin</button>
      <button id="btnUndo" class="undo">Undo Last Move</button>
    </div>
  </div>

  <div id="banner" class="banner"></div>
  <div id="progressPanel" class="progress-panel">
    <div class="progress-top">
      <strong id="progStage">Scanning...</strong>
      <span id="progCount">0 / 0</span>
    </div>
    <div class="progress-track"><div id="progFill" class="progress-fill"></div></div>
    <div class="progress-sub">
      <span id="progMsg"></span>
      <span id="progMeta"></span>
    </div>
  </div>
  <div id="app">Loading plan...</div>

<script>
let STATE = null;
const SELECTED = new Set();
let POLL_TIMER = null;

function stopPolling() {
  if (POLL_TIMER) { clearInterval(POLL_TIMER); POLL_TIMER = null; }
}

function renderProgress(prog) {
  const panel = document.getElementById('progressPanel');
  if (!prog || prog.state === 'idle') {
    panel.classList.remove('open');
    return;
  }
  const btn = document.getElementById('btnScanFolder');
  if (prog.state === 'running') {
    panel.classList.add('open');
    if (btn) btn.disabled = true;
    const total = Number(prog.total || 0);
    const cur = Number(prog.current || 0);
    const pct = total > 0 ? Math.min(100, Math.round(cur * 100 / total)) : 8;
    const stageLabels = {
      loading_models: 'Loading ONNX models',
      discovering: 'Discovering images',
      analyzing: 'Analyzing photos',
      clustering: 'Grouping & ranking',
    };
    document.getElementById('progStage').textContent =
      `${stageLabels[prog.stage] || prog.stage || 'Scanning'} — ${prog.folder || ''}`;
    document.getElementById('progCount').textContent =
      total > 0 ? `${cur} / ${total} (${pct}%)` : 'Preparing...';
    document.getElementById('progFill').style.width = `${pct}%`;
    document.getElementById('progMsg').textContent = prog.message || prog.current_file || '';
    document.getElementById('progMeta').textContent =
      `cache: ${prog.cache_hits || 0} · skipped: ${prog.errors || 0} · elapsed: ${Number(prog.elapsed_sec || 0).toFixed(1)}s`;
    return;
  }
  if (btn) btn.disabled = false;
  panel.classList.remove('open');
}

function startPolling() {
  stopPolling();
  POLL_TIMER = setInterval(async () => {
    try {
      const res = await fetch('/api/progress');
      const prog = await res.json();
      renderProgress(prog);
      if (prog.state === 'done') {
        stopPolling();
        const s = prog.summary || {};
        showBanner(
          `SnapSweep finished in ${fmtDuration(s.elapsed_sec ?? prog.elapsed_sec)}: ${s.total_photos ?? 0} photo(s), ${s.total_groups ?? 0} group(s), ${s.review_candidates ?? 0} duplicate(s).`,
          'ok'
        );
        await loadState(true);
      } else if (prog.state === 'error') {
        stopPolling();
        showBanner(`Scan failed: ${prog.error || 'Unknown error'}`, 'err');
      }
    } catch (err) {
      stopPolling();
      showBanner(String(err), 'err');
    }
  }, 400);
}

function esc(s) {
  return String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}

function fmtDuration(sec) {
  if (sec == null || isNaN(sec)) return '';
  const s = Number(sec);
  if (s < 60) return `${s.toFixed(1)}s`;
  const m = Math.floor(s / 60);
  const r = Math.round(s - m * 60);
  if (m < 60) return `${m}m ${r}s`;
  const h = Math.floor(m / 60);
  return `${h}h ${m % 60}m ${r}s`;
}

function fmtBytes(n) {
  let v = Number(n || 0);
  for (const u of ['B','KB','MB','GB']) {
    if (v < 1024 || u === 'GB') return u === 'B' ? `${v} B` : `${v.toFixed(1)} ${u}`;
    v /= 1024;
  }
  return `${n} B`;
}

function fmtTs(ts, src) {
  if (ts == null) return 'No date';
  const d = new Date(ts * 1000).toISOString().replace('T', ' ').slice(0, 19);
  return `${d} (${src || 'exif'})`;
}

function showBanner(msg, kind='ok') {
  const el = document.getElementById('banner');
  el.textContent = msg;
  el.className = `banner ${kind}`;
  el.style.display = 'block';
}

function getSizeMap() {
  const map = new Map();
  if (!STATE) return map;
  for (const g of STATE.plan.groups || []) {
    for (const it of g.photos || []) map.set(it.path, Number(it.size || 0));
  }
  for (const it of STATE.plan.flagged_unique || []) map.set(it.path, Number(it.size || 0));
  return map;
}

function updateCounts() {
  const sizes = getSizeMap();
  let selBytes = 0;
  for (const p of SELECTED) selBytes += sizes.get(p) || 0;
  document.getElementById('selCount').textContent = `${SELECTED.size} selected (${fmtBytes(selBytes)})`;
  document.getElementById('btnMoveReview').disabled = SELECTED.size === 0;
  document.getElementById('btnTrash').disabled = SELECTED.size === 0;
  document.getElementById('btnUndo').disabled = !(STATE && STATE.has_manifest);

  const savVal = document.getElementById('statSavingsVal');
  const savSub = document.getElementById('statSavingsSub');
  const selVal = document.getElementById('statSelectedVal');
  const selSub = document.getElementById('statSelectedSub');
  if (savVal && STATE) {
    const totalBytes = STATE.plan.summary?.total_bytes;
    savVal.textContent = fmtBytes(selBytes);
    const pct = totalBytes ? ` · ${(selBytes * 100 / totalBytes).toFixed(1)}% of library` : '';
    savSub.textContent = `${SELECTED.size} selected photo(s)${pct}`;
  }
  if (selVal) {
    selVal.textContent = String(SELECTED.size);
    selSub.textContent = `${fmtBytes(selBytes)} to remove/review`;
  }
}

function defaultSelectDuplicates() {
  SELECTED.clear();
  if (!STATE) return;
  for (const g of STATE.plan.groups || []) {
    for (const item of g.photos || []) {
      if (!item.is_keeper && STATE.exists[item.path]) {
        SELECTED.add(item.path);
      }
    }
  }
}

function togglePath(path, checked) {
  if (checked && STATE.exists[path]) SELECTED.add(path);
  else SELECTED.delete(path);
  const card = document.querySelector(`[data-path="${CSS.escape(path)}"]`);
  if (card) {
    card.classList.toggle('selected', SELECTED.has(path));
    const chk = card.querySelector('input[type="checkbox"]');
    if (chk) chk.checked = SELECTED.has(path);
    const lbl = card.querySelector('.chk-label');
    if (lbl && STATE.exists[path]) lbl.textContent = SELECTED.has(path) ? 'Selected' : 'Keep';
    const isKeeper = card.dataset.keeper === '1';
    card.classList.toggle('keeper', isKeeper && !SELECTED.has(path));
  }
  updateCounts();
}

function renderCard(item, sectionKind) {
  const path = item.path;
  const exists = !!STATE.exists[path];
  const isKeeper = !!item.is_keeper;
  const checked = exists && SELECTED.has(path);
  const classes = ['card'];
  if (isKeeper && !checked) classes.push('keeper');
  if (checked) classes.push('selected');
  if (!exists) classes.push('missing');

  const label = !exists
    ? '<span class="pill info">MOVED / MISSING</span>'
    : sectionKind === 'unique'
      ? '<span class="pill info">UNIQUE — REVIEW</span>'
      : isKeeper
        ? '<span class="pill keeper">KEEPER</span>'
        : '<span class="pill review">DUPLICATE</span>';

  const badges = (item.badges || []).map(b => {
    const cls = ['Eyes Closed','Edge-Cropped','Blurry Face','Blurry'].includes(b) ? 'pill warn' : 'pill info';
    return `<span class="${cls}">${esc(b)}</span>`;
  }).join('');

  const m = item.metrics || {};
  const eyesTxt = m.eyes_open != null ? Number(m.eyes_open).toFixed(2) : 'n/a';
  const scoreHtml = item.score != null ? ` <strong>Score: ${Number(item.score).toFixed(3)}</strong>` : '';
  const fname = path.split(/[/\\]/).pop();

  return `
    <div class="${classes.join(' ')}" data-path="${esc(path)}" data-keeper="${isKeeper ? '1' : '0'}">
      <div class="card-top">
        <label class="chk-wrap">
          <input type="checkbox" class="photo-chk" data-path="${esc(path)}" ${checked ? 'checked' : ''} ${!exists ? 'disabled' : ''} />
          <span class="chk-label">${!exists ? 'Moved' : (checked ? 'Selected' : 'Keep')}</span>
        </label>
      </div>
      <img class="photo-img" data-path="${esc(path)}" src="/thumb?path=${encodeURIComponent(path)}" alt="${esc(fname)}" loading="lazy" />
      <div class="card-body">
        <div class="fname">${esc(fname)}</div>
        <div>${label}${scoreHtml}</div>
        <div>${badges}</div>
        <div class="dim" style="margin-top:6px;">
          ${item.width}×${item.height} · ${fmtBytes(item.size)}<br/>
          sharp: ${m.sharpness_full ?? 0} · faces: ${m.face_count ?? 0}${sectionKind==='group' ? ' · eyes: ' + eyesTxt : ''}<br/>
          ${esc(fmtTs(item.capture_ts, item.ts_source))}
        </div>
      </div>
    </div>`;
}

function render() {
  const plan = STATE.plan;
  const s = plan.summary || {};
  const st = plan.inference_status || {};
  const groups = plan.groups || [];
  const uniq = plan.flagged_unique || [];

  const inGroupsCount = groups.reduce((acc, g) => acc + (g.photos || []).length, 0);
  const totalPhotos = s.total_photos ?? (inGroupsCount + uniq.length);
  const excludedCount = s.excluded_count ?? Math.max(0, totalPhotos - inGroupsCount);
  const groupedBytes = s.grouped_bytes ?? groups.reduce(
    (acc, g) => acc + (g.photos || []).reduce((a, it) => a + Number(it.size || 0), 0), 0
  );
  const totalBytesTxt = s.total_bytes != null ? fmtBytes(s.total_bytes) : 'n/a';
  const movedBytes = (STATE.moved_bytes != null) ? fmtBytes(STATE.moved_bytes) : null;

  const totalBytesNum = Number(s.total_bytes || 0);
  const savedBytesNum = Number(STATE.saved_bytes || 0);
  const removedCount = Number(STATE.removed_count || 0);
  const movedReviewCount = Number(STATE.moved_review_count || 0);
  const trashedCount = Number(STATE.trashed_count || 0);
  const remainingCount = Math.max(0, totalPhotos - removedCount);
  const remainingBytes = totalBytesNum > 0 ? Math.max(0, totalBytesNum - savedBytesNum) : null;
  const savedPct = totalBytesNum > 0 ? ` · ${(savedBytesNum * 100 / totalBytesNum).toFixed(1)}% of library` : '';
  const breakdownParts = [];
  if (movedReviewCount > 0) breakdownParts.push(`${movedReviewCount} in _CleanupFolder/`);
  if (trashedCount > 0) breakdownParts.push(`${trashedCount} recycled`);
  const removedOther = removedCount - movedReviewCount - trashedCount;
  if (removedOther > 0) breakdownParts.push(`${removedOther} moved/removed`);
  const breakdownTxt = breakdownParts.length ? breakdownParts.join(' · ') : 'No removals yet';

  const elapsedTxt = s.elapsed_sec != null ? ` · took ${fmtDuration(s.elapsed_sec)}` : '';
  let html = `
    <div class="header">
      <h1>SnapSweep — Duplicate &amp; Burst Cleanup</h1>
      <div class="folder-bar">
        <input id="folderInput" class="folder-input" type="text" value="${esc(plan.input_dir || STATE.default_dir || '')}" placeholder="Enter or browse a photo folder..." />
        <button id="btnBrowse">Browse...</button>
        <button id="btnScanFolder" class="primary">Scan Folder</button>
      </div>
      <div class="stats-row-label">Library &amp; Grouping</div>
      <div class="stats-grid">
        <div class="stat-box processed">
          <div class="stat-label">Processed</div>
          <div class="stat-value">${totalBytesTxt}</div>
          <div class="stat-sub">${totalPhotos} photo(s) scanned${elapsedTxt}</div>
        </div>
        <div class="stat-box">
          <div class="stat-label">In Grouping</div>
          <div class="stat-value">${inGroupsCount}</div>
          <div class="stat-sub">${groups.length} group(s) · ${fmtBytes(groupedBytes)}</div>
        </div>
        <div class="stat-box">
          <div class="stat-label">Excluded (Unique)</div>
          <div class="stat-value">${excludedCount}</div>
          <div class="stat-sub">${uniq.length} flagged for review</div>
        </div>
      </div>
      <div class="stats-row-label">Pending Selection</div>
      <div class="stats-grid">
        <div class="stat-box savings">
          <div class="stat-label">Space You Can Save</div>
          <div class="stat-value" id="statSavingsVal">0 B</div>
          <div class="stat-sub" id="statSavingsSub">0 selected photo(s)</div>
        </div>
        <div class="stat-box">
          <div class="stat-label">Selected Now</div>
          <div class="stat-value" id="statSelectedVal">0</div>
          <div class="stat-sub" id="statSelectedSub">0 B to remove/review</div>
        </div>
      </div>
      <div class="stats-row-label">Already Saved</div>
      <div class="stats-grid">
        <div class="stat-box saved-done">
          <div class="stat-label">Memory Already Saved</div>
          <div class="stat-value" id="statSavedDoneVal">${fmtBytes(savedBytesNum)}</div>
          <div class="stat-sub" id="statSavedDoneSub">${removedCount} photo(s) removed${savedPct}</div>
        </div>
        <div class="stat-box">
          <div class="stat-label">Moved / Recycled</div>
          <div class="stat-value" id="statMovedCountVal">${removedCount}</div>
          <div class="stat-sub">${esc(breakdownTxt)}</div>
        </div>
        <div class="stat-box">
          <div class="stat-label">Remaining on Disk</div>
          <div class="stat-value">${remainingCount}</div>
          <div class="stat-sub">${remainingBytes != null ? fmtBytes(remainingBytes) + ' remaining' : 'n/a'}</div>
        </div>
      </div>
      <div class="meta-grid">
        <span>Scene: <code>${esc(st.scene_mode)} (${esc(st.scene_model_name)})</code></span>
        <span>Face: <code>${esc(st.face_mode)}</code></span>
        <span>Eye: <code>${esc(st.eye_mode)}</code></span>
      </div>
      <div class="dim" style="margin-top:8px;">Click any photo or checkbox to toggle between <strong>Keep</strong> and <strong>Selected</strong>. Nothing moves until you click an action button.</div>
    </div>`;

  for (const g of groups) {
    const tiers = (g.match_tiers || []).join(', ');
    const sim = `avg scene sim: ${Number(g.avg_scene_sim || 0).toFixed(3)}` +
      (g.max_face_sim != null ? ` · max face sim: ${Number(g.max_face_sim).toFixed(3)}` : '');
    const warn = g.low_metadata_confidence ? '<span class="pill warn">Low metadata confidence</span>' : '';
    html += `
      <div class="group">
        <div class="group-head">
          <h3>${esc(g.group_id)} (${(g.photos||[]).length} photos) ${warn}</h3>
          <span class="dim">tiers: <code>${esc(tiers)}</code> · ${esc(sim)}</span>
        </div>
        <div class="photos">${(g.photos||[]).map(it => renderCard(it, 'group')).join('')}</div>
      </div>`;
  }

  if (uniq.length) {
    html += `
      <div class="group">
        <div class="group-head">
          <h2>Unique Photos Flagged for Quality Review (${uniq.length})</h2>
          <span class="dim">Not duplicates — unchecked by default</span>
        </div>
        <div class="photos">${uniq.map(it => renderCard(it, 'unique')).join('')}</div>
      </div>`;
  }

  document.getElementById('app').innerHTML = html;
  updateCounts();
}

async function loadState(resetSelection=false) {
  const res = await fetch('/api/state');
  STATE = await res.json();
  if (resetSelection) defaultSelectDuplicates();
  else {
    for (const p of Array.from(SELECTED)) {
      if (!STATE.exists[p]) SELECTED.delete(p);
    }
  }
  render();
}

async function runAction(mode) {
  const paths = Array.from(SELECTED);
  if (!paths.length) return;
  const msg = mode === 'trash'
    ? `Send ${paths.length} selected photo(s) to the Recycle Bin?`
    : `Move ${paths.length} selected photo(s) to _CleanupFolder/? (Undoable)`;
  if (!confirm(msg)) return;
  try {
    const res = await fetch('/api/apply', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({paths, mode}),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || 'Action failed');
    showBanner(`${mode === 'trash' ? 'Sent to Recycle Bin' : 'Moved to _CleanupFolder/'}: ${data.applied} file(s), skipped ${data.missing}. Manifest: ${data.manifest_path}`, 'ok');
    await loadState(false);
  } catch (err) {
    showBanner(String(err), 'err');
  }
}

async function runUndo() {
  if (!confirm('Undo the last move recorded in manifest.json?')) return;
  try {
    const res = await fetch('/api/undo', {method: 'POST'});
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || 'Undo failed');
    showBanner(`Restored ${data.restored} file(s); skipped ${data.skipped} (Recycle Bin items must be restored manually).`, 'ok');
    await loadState(true);
  } catch (err) {
    showBanner(String(err), 'err');
  }
}

document.getElementById('btnSelectDup').onclick = () => { defaultSelectDuplicates(); render(); };
document.getElementById('btnSelectUnique').onclick = () => {
  for (const it of (STATE?.plan.flagged_unique || [])) {
    if (STATE.exists[it.path]) SELECTED.add(it.path);
  }
  render();
};
document.getElementById('btnSelectNone').onclick = () => { SELECTED.clear(); render(); };
document.getElementById('btnMoveReview').onclick = () => runAction('review');
document.getElementById('btnTrash').onclick = () => runAction('trash');
document.getElementById('btnUndo').onclick = runUndo;

document.getElementById('app').addEventListener('change', (ev) => {
  const chk = ev.target.closest('input.photo-chk');
  if (!chk) return;
  togglePath(chk.dataset.path, chk.checked);
});
document.getElementById('app').addEventListener('click', async (ev) => {
  if (ev.target.id === 'btnBrowse') {
    const inp = document.getElementById('folderInput');
    try {
      const res = await fetch('/api/browse', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({initial_dir: inp ? inp.value : ''}),
      });
      const data = await res.json();
      if (data.path && inp) inp.value = data.path;
      else if (data.message) showBanner(data.message, 'err');
    } catch (err) {
      showBanner(String(err), 'err');
    }
    return;
  }
  if (ev.target.id === 'btnScanFolder') {
    const inp = document.getElementById('folderInput');
    const folder = inp ? inp.value.trim() : '';
    if (!folder) { showBanner('Please enter or browse a folder path first.', 'err'); return; }
    ev.target.disabled = true;
    showBanner(`Scanning ${folder} ... this may take a moment on first run.`, 'ok');
    try {
      const res = await fetch('/api/scan', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({folder}),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Scan failed');
      renderProgress({state: 'running', folder, stage: 'loading_models', current: 0, total: 0, message: 'Starting scan...'});
      startPolling();
    } catch (err) {
      showBanner(String(err), 'err');
      ev.target.disabled = false;
    }
    return;
  }
  const img = ev.target.closest('img.photo-img');
  if (!img) return;
  const p = img.dataset.path;
  if (STATE?.exists[p]) togglePath(p, !SELECTED.has(p));
});

loadState(true);
fetch('/api/progress').then(r => r.json()).then(p => {
  if (p && p.state === 'running') {
    renderProgress(p);
    startPolling();
  }
}).catch(() => {});
</script>
</body>
</html>
"""


class _ReviewState:
    def __init__(self, plan_path: Path | None, manifest_path: Path | None) -> None:
        self.base_dir = Path(__file__).resolve().parent.parent
        self.plan_path: Path | None = plan_path.resolve() if plan_path else None
        if manifest_path is not None:
            self.manifest_path: Path | None = manifest_path.resolve()
        elif self.plan_path is not None:
            self.manifest_path = self.plan_path.with_name("manifest.json")
        else:
            self.manifest_path = None
        self.history_path: Path | None = self.manifest_path.with_name("ui_history.json") if self.manifest_path else None
        if self.plan_path is not None and self.plan_path.exists():
            self.plan: dict[str, Any] = json.loads(self.plan_path.read_text(encoding="utf-8"))
        else:
            self.plan = {
                "version": 1,
                "input_dir": "",
                "inference_status": {"scene_mode": "ready", "scene_model_name": "none", "face_mode": "ready", "eye_mode": "ready"},
                "summary": {
                    "total_photos": 0,
                    "in_groups_count": 0,
                    "excluded_count": 0,
                    "total_groups": 0,
                    "review_candidates": 0,
                    "flagged_unique": 0,
                    "total_bytes": 0,
                    "grouped_bytes": 0,
                    "potential_savings_bytes": 0,
                },
                "groups": [],
                "flagged_unique": [],
            }
        self.thumb_cache: dict[str, bytes] = {}
        self.lock = threading.Lock()
        self.progress_lock = threading.Lock()
        self.progress: dict[str, Any] = {
            "state": "idle",
            "folder": "",
            "stage": "",
            "current": 0,
            "total": 0,
            "current_file": "",
            "cache_hits": 0,
            "errors": 0,
            "elapsed_sec": 0.0,
            "message": "",
            "error": None,
            "summary": None,
        }
        self.scan_thread: threading.Thread | None = None
        self.action_by_path: dict[str, str] = self._load_action_history()

    def get_progress(self) -> dict[str, Any]:
        with self.progress_lock:
            return dict(self.progress)

    def start_background_scan(self, target: Path) -> bool:
        import argparse
        from .cli import _cmd_scan

        with self.progress_lock:
            if self.progress.get("state") == "running":
                return False
            self.progress = {
                "state": "running",
                "folder": str(target),
                "stage": "loading_models",
                "current": 0,
                "total": 0,
                "current_file": "",
                "cache_hits": 0,
                "errors": 0,
                "elapsed_sec": 0.0,
                "message": "Starting SnapSweep...",
                "error": None,
                "summary": None,
            }

        slug = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in target.name).strip("_") or "scan"
        out_dir = (self.plan_path.parent.parent if self.plan_path else self.base_dir) / f"output_snapsweep_{slug}"

        def _cb(update: dict[str, Any]) -> None:
            with self.progress_lock:
                self.progress.update(update)
                self.progress["state"] = "running"

        def _worker() -> None:
            try:
                ns = argparse.Namespace(
                    input_dir=str(target),
                    out=str(out_dir),
                    config=None,
                    cache=None,
                    time_window=None,
                    gps_radius=None,
                    no_exif_fallback=False,
                    allow_fallback=False,
                    eye_heuristic=True,
                    no_thumbnails=True,
                )
                rc = _cmd_scan(ns, progress_cb=_cb)
                if rc != 0:
                    raise RuntimeError("Scan failed. Check folder contents.")
                self.reload_plan(out_dir / "plan.json")
                with self.progress_lock:
                    self.progress["state"] = "done"
                    self.progress["stage"] = "done"
                    self.progress["message"] = "Completed"
                    self.progress["summary"] = self.plan.get("summary", {})
            except Exception as exc:
                with self.progress_lock:
                    self.progress["state"] = "error"
                    self.progress["stage"] = "error"
                    self.progress["error"] = str(exc)

        self.scan_thread = threading.Thread(target=_worker, daemon=True)
        self.scan_thread.start()
        return True

    def _load_action_history(self) -> dict[str, str]:
        if self.history_path and self.history_path.exists():
            try:
                data = json.loads(self.history_path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return {str(Path(k).resolve()): str(v) for k, v in data.items()}
            except Exception:
                pass
        # Seed from existing manifest.json if available
        out: dict[str, str] = {}
        if self.manifest_path and self.manifest_path.exists():
            try:
                mf = json.loads(self.manifest_path.read_text(encoding="utf-8"))
                for op in mf.get("operations", []):
                    src = op.get("src")
                    action = op.get("action")
                    if src and action in ("move", "trash"):
                        out[str(Path(src).resolve())] = "review" if action == "move" else "trash"
            except Exception:
                pass
        return out

    def _save_action_history(self) -> None:
        if not self.history_path:
            return
        try:
            self.history_path.write_text(json.dumps(self.action_by_path, indent=2), encoding="utf-8")
        except Exception:
            pass

    def record_manifest_actions(self, manifest_file: Path, mode: str) -> None:
        if not manifest_file.exists():
            return
        try:
            mf = json.loads(manifest_file.read_text(encoding="utf-8"))
            label = "review" if mode == "review" else "trash"
            for op in mf.get("operations", []):
                src = op.get("src")
                if src:
                    self.action_by_path[str(Path(src).resolve())] = label
            self._save_action_history()
        except Exception:
            pass

    def clear_restored_actions(self) -> None:
        restored = [k for k in self.action_by_path if Path(k).exists()]
        if restored:
            for k in restored:
                self.action_by_path.pop(k, None)
            self._save_action_history()

    def all_plan_paths(self) -> list[str]:
        paths: list[str] = []
        for g in self.plan.get("groups", []):
            for it in g.get("photos", []):
                paths.append(it["path"])
        for it in self.plan.get("flagged_unique", []):
            paths.append(it["path"])
        return paths

    def snapshot(self) -> dict[str, Any]:
        all_paths = self.all_plan_paths()
        exists = {p: Path(p).exists() for p in all_paths}
        sizes: dict[str, int] = {}
        for g in self.plan.get("groups", []):
            for it in g.get("photos", []):
                sizes[it["path"]] = int(it.get("size", 0))
        for it in self.plan.get("flagged_unique", []):
            sizes[it["path"]] = int(it.get("size", 0))

        # Prune any history entries whose files are back on disk
        self.clear_restored_actions()

        saved_bytes = 0
        removed_count = 0
        moved_review_count = 0
        trashed_count = 0
        for p, sz in sizes.items():
            if not exists.get(p, False):
                removed_count += 1
                saved_bytes += sz
                act = self.action_by_path.get(str(Path(p).resolve()))
                if act == "review":
                    moved_review_count += 1
                elif act == "trash":
                    trashed_count += 1

        # Ensure older plan.json files still display total_bytes in UI
        if "total_bytes" not in self.plan.get("summary", {}):
            cache_path = self.plan.get("cache_path")
            if cache_path and Path(cache_path).exists():
                import sqlite3

                try:
                    conn = sqlite3.connect(str(cache_path))
                    row = conn.execute("SELECT COALESCE(SUM(size), 0) FROM photos").fetchone()
                    conn.close()
                    if row:
                        self.plan.setdefault("summary", {})["total_bytes"] = int(row[0])
                except Exception:
                    pass
        return {
            "plan": self.plan,
            "default_dir": default_photo_dir(self.plan.get("input_dir")),
            "exists": exists,
            "saved_bytes": saved_bytes,
            "moved_bytes": saved_bytes if saved_bytes > 0 else None,
            "removed_count": removed_count,
            "moved_review_count": moved_review_count,
            "trashed_count": trashed_count,
            "has_manifest": bool(self.manifest_path and self.manifest_path.exists()),
            "manifest_path": str(self.manifest_path) if self.manifest_path else "",
        }

    def reload_plan(self, new_plan_path: Path) -> None:
        self.plan_path = new_plan_path.resolve()
        self.manifest_path = self.plan_path.with_name("manifest.json")
        self.history_path = self.plan_path.with_name("ui_history.json")
        self.plan = json.loads(self.plan_path.read_text(encoding="utf-8"))
        self.action_by_path = self._load_action_history()
        with self.lock:
            self.thumb_cache.clear()

    def get_thumbnail(self, raw_path: str) -> bytes | None:
        allowed = {str(Path(p).resolve()) for p in self.all_plan_paths()}
        resolved = str(Path(raw_path).resolve())
        if resolved not in allowed or not Path(resolved).exists():
            return None
        with self.lock:
            cached = self.thumb_cache.get(resolved)
            if cached is not None:
                return cached
        _ensure_heif_support()
        from PIL import Image, ImageOps

        with Image.open(resolved) as img:
            img = ImageOps.exif_transpose(img).convert("RGB")
            img.thumbnail((360, 360), Image.Resampling.BILINEAR)
            buf = BytesIO()
            img.save(buf, format="JPEG", quality=80)
            data = buf.getvalue()
        with self.lock:
            self.thumb_cache[resolved] = data
        return data


class _SingleBindHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = False


def create_server(
    plan_path: Path | str | None = None,
    host: str = "127.0.0.1",
    port: int = 8765,
    manifest_path: Path | str | None = None,
) -> ThreadingHTTPServer:
    plan_file = Path(plan_path).resolve() if plan_path else None
    mf_path = Path(manifest_path).resolve() if manifest_path else (plan_file.parent / "manifest.json" if plan_file else None)
    state = _ReviewState(plan_file, mf_path)

    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, _format: str, *_args: Any) -> None:
            return

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path == "/":
                body = _UI_HTML.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if parsed.path == "/api/state":
                self._send_json(HTTPStatus.OK, state.snapshot())
                return
            if parsed.path == "/api/progress":
                self._send_json(HTTPStatus.OK, state.get_progress())
                return
            if parsed.path == "/thumb":
                qs = urllib.parse.parse_qs(parsed.query)
                target = qs.get("path", [""])[0]
                data = state.get_thumbnail(target) if target else None
                if data is None:
                    self.send_error(HTTPStatus.NOT_FOUND, "Thumbnail not found")
                    return
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Cache-Control", "max-age=300")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return
            self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path == "/api/apply":
                try:
                    if not state.plan_path:
                        self._send_json(HTTPStatus.BAD_REQUEST, {"error": "No scan plan loaded yet. Scan a folder first."})
                        return
                    length = int(self.headers.get("Content-Length") or "0")
                    body = json.loads(self.rfile.read(length).decode("utf-8"))
                    paths = body.get("paths") or []
                    mode = str(body.get("mode") or "review")
                    mf, applied, skipped = apply_selected_paths(
                        state.plan_path, paths, mode=mode, manifest_path=state.manifest_path
                    )
                    state.record_manifest_actions(mf, mode)
                    self._send_json(
                        HTTPStatus.OK,
                        {"applied": applied, "missing": skipped, "manifest_path": str(mf), "mode": mode},
                    )
                except Exception as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return
            if parsed.path == "/api/browse":
                try:
                    length = int(self.headers.get("Content-Length") or "0")
                    body = json.loads(self.rfile.read(length).decode("utf-8") or "{}") if length else {}
                    chosen = browse_folder_dialog(body.get("initial_dir") or state.plan.get("input_dir"))
                    if chosen:
                        self._send_json(HTTPStatus.OK, {"path": chosen})
                    else:
                        self._send_json(HTTPStatus.OK, {"path": None, "message": "No folder selected."})
                except Exception as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return
            if parsed.path == "/api/scan":
                try:
                    length = int(self.headers.get("Content-Length") or "0")
                    body = json.loads(self.rfile.read(length).decode("utf-8"))
                    folder = str(body.get("folder") or "").strip()
                    target = Path(folder).resolve()
                    if not target.is_dir():
                        self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Folder does not exist: {target}"})
                        return
                    if not state.start_background_scan(target):
                        self._send_json(HTTPStatus.CONFLICT, {"error": "A scan is already running."})
                        return
                    self._send_json(HTTPStatus.ACCEPTED, {"started": True, "folder": str(target)})
                except Exception as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return
            if parsed.path == "/api/undo":
                try:
                    if not state.manifest_path or not state.manifest_path.exists():
                        self._send_json(HTTPStatus.BAD_REQUEST, {"error": "No manifest.json found to undo."})
                        return
                    restored, skipped = undo_manifest(state.manifest_path)
                    state.clear_restored_actions()
                    self._send_json(HTTPStatus.OK, {"restored": restored, "skipped": skipped})
                except Exception as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return
            self.send_error(HTTPStatus.NOT_FOUND)

    return _SingleBindHTTPServer((host, port), Handler)


def serve_ui(
    plan_path: Path | str | None = None,
    host: str = "127.0.0.1",
    port: int = 8765,
    manifest_path: Path | str | None = None,
    open_browser: bool = True,
) -> None:
    server = create_server(plan_path, host=host, port=port, manifest_path=manifest_path)
    actual_port = server.server_address[1]
    url = f"http://{host}:{actual_port}/"
    print(f"Interactive review UI running at {url}")
    print("Press Ctrl+C to stop.")
    if open_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping UI server.")
    finally:
        server.server_close()
