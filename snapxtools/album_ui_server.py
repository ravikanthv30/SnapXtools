"""SnapSort — Interactive Album Organizer UI (folder picker, searchable bottom-sheet picker, batch move, copy/move/undo)."""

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
from .safe_actions import apply_albums_plan, undo_manifest

_ALBUM_UI_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>SnapSort — Album Organizer</title>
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
  body { margin: 0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; background: var(--bg); color: var(--text); padding: 16px 24px 72px; }
  h1, h2, h3 { margin: 0 0 6px 0; }
  .toolbar {
    position: sticky; top: 0; z-index: 40;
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
  button.primary { background: rgba(46,160,67,0.22); border-color: var(--green); color: #6ee787; }
  button.warn { background: rgba(210,153,34,0.22); border-color: var(--amber); color: #f0c969; }
  button.undo { background: rgba(88,166,255,0.18); border-color: var(--blue); color: #79c0ff; }
  button.move-chip { padding: 5px 10px; font-size: 12px; width: 100%; background: #141923; }
  .banner {
    display: none; padding: 10px 14px; border-radius: 8px; margin-bottom: 16px;
    border: 1px solid var(--blue); background: rgba(88,166,255,0.14); font-size: 13.5px;
  }
  .banner.ok { border-color: var(--green); background: rgba(46,160,67,0.16); color: #a7f3b6; }
  .banner.err { border-color: var(--red); background: rgba(248,81,73,0.16); color: #ffb3ae; }
  .header { background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 18px 20px; margin-bottom: 20px; }
  .folder-bar { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-top: 12px; }
  .folder-input {
    flex: 2; min-width: 240px; background: #0a0c10; color: var(--text);
    border: 1px solid var(--border); border-radius: 6px; padding: 7px 10px; font-size: 13px;
  }
  .home-input {
    flex: 1; min-width: 140px; max-width: 220px; background: #0a0c10; color: var(--text);
    border: 1px solid var(--border); border-radius: 6px; padding: 7px 10px; font-size: 13px;
  }
  .stats-row-label { font-size: 11px; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); margin: 14px 0 6px; font-weight: 700; }
  .stats-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 12px; }
  .stat-box { background: var(--card); border: 1px solid var(--border); border-radius: 8px; padding: 12px 14px; }
  .stat-box.accent { border: 2px solid var(--blue); background: rgba(88,166,255,0.12); grid-column: span 2; }
  .stat-label { font-size: 11.5px; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); font-weight: 600; }
  .stat-value { font-size: 26px; font-weight: 800; margin-top: 3px; }
  .stat-box.accent .stat-value { font-size: 34px; font-weight: 800; color: #79c0ff; }
  .stat-sub { font-size: 12px; color: var(--muted); margin-top: 2px; }
  @media (max-width: 640px) { .stat-box.accent { grid-column: span 1; } }
  .group { background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 16px; margin-bottom: 18px; }
  .group.disabled-alb { opacity: 0.55; }
  .group-head { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 10px; margin-bottom: 12px; }
  .alb-title-row { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }
  .alb-name-input {
    background: #0a0c10; color: var(--text); border: 1px solid var(--border);
    border-radius: 6px; padding: 6px 10px; font-size: 15px; font-weight: 700; min-width: 250px;
  }
  .pill { display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11.5px; font-weight: 600; background: #263042; color: var(--text); }
  .pill.trip { background: rgba(88,166,255,0.2); color: #79c0ff; border: 1px solid var(--blue); }
  .pill.outing { background: rgba(46,160,67,0.2); color: #56d364; border: 1px solid var(--green); }
  .pill.event { background: rgba(210,153,34,0.2); color: #f0c969; border: 1px solid var(--amber); }
  .pill.skip { background: #263042; color: var(--muted); }
  .photos { display: grid; grid-template-columns: repeat(auto-fill, minmax(215px, 1fr)); gap: 14px; }
  .card { background: var(--card); border: 2px solid var(--border); border-radius: 8px; overflow: hidden; display: flex; flex-direction: column; position: relative; }
  .card.picked { border-color: var(--blue); box-shadow: 0 0 0 1px rgba(88,166,255,0.45); }
  .card-chk {
    position: absolute; top: 8px; left: 8px; z-index: 2;
    background: rgba(15,17,21,0.82); border: 1px solid var(--border); border-radius: 6px;
    padding: 4px 6px; display: inline-flex; align-items: center; cursor: pointer;
  }
  .card-chk input { width: 15px; height: 15px; cursor: pointer; accent-color: var(--blue); }
  .card img { width: 100%; height: 175px; object-fit: cover; background: #0a0c10; display: block; cursor: pointer; }
  .card-body { padding: 9px 10px; font-size: 12px; line-height: 1.45; display: flex; flex-direction: column; gap: 6px; }
  .fname { font-weight: 600; word-break: break-word; }
  .dim { color: var(--muted); }
  code { background: #0a0c10; padding: 2px 6px; border-radius: 4px; font-size: 12px; }

  /* Scalable Android-style Searchable Bottom-Sheet / Modal Picker */
  .sheet-backdrop {
    display: none; position: fixed; inset: 0; z-index: 100;
    background: rgba(0,0,0,0.68); align-items: flex-end; justify-content: center;
  }
  .sheet-backdrop.open { display: flex; }
  @media (min-width: 720px) { .sheet-backdrop.open { align-items: center; } }
  .sheet {
    width: 100%; max-width: 520px; max-height: 82vh;
    background: var(--panel); border: 1px solid var(--border);
    border-radius: 14px 14px 0 0; display: flex; flex-direction: column; overflow: hidden;
    box-shadow: 0 18px 48px rgba(0,0,0,0.65);
  }
  @media (min-width: 720px) { .sheet { border-radius: 14px; } }
  .sheet-head { padding: 14px 16px; border-bottom: 1px solid var(--border); display: flex; justify-content: space-between; align-items: center; }
  .sheet-search { padding: 10px 16px; border-bottom: 1px solid var(--border); }
  .sheet-search input {
    width: 100%; background: #0a0c10; color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 9px 12px; font-size: 14px;
  }
  .sheet-quick { padding: 10px 16px; border-bottom: 1px solid var(--border); display: flex; flex-wrap: wrap; gap: 8px; }
  .sheet-list { overflow-y: auto; padding: 8px 12px 16px; display: flex; flex-direction: column; gap: 6px; }
  .sheet-item {
    display: flex; justify-content: space-between; align-items: center; gap: 8px;
    padding: 10px 12px; border-radius: 8px; background: var(--card); border: 1px solid var(--border);
    cursor: pointer; text-align: left; width: 100%;
  }
  .sheet-item:hover { border-color: var(--blue); }
  .sheet-section-lbl { font-size: 11px; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted); padding: 6px 4px 2px; font-weight: 700; }
</style>
</head>
<body>
  <div class="toolbar">
    <div class="btn-row">
      <button id="btnNewAlbum">+ New Album</button>
      <button id="btnBatchMove" class="undo" disabled>Move 0 Selected...</button>
      <button id="btnClearPick" disabled>Clear Selection</button>
      <span class="dim" id="toolbarSummary"></span>
    </div>
    <div class="btn-row">
      <button id="btnCopy" class="primary">Copy to Albums/</button>
      <button id="btnMove" class="warn">Move to Albums/</button>
      <button id="btnUndo" class="undo">Undo Last Action</button>
    </div>
  </div>
  <div id="banner" class="banner"></div>
  <div id="app">Loading SnapSort...</div>

  <!-- Scalable searchable album picker sheet -->
  <div id="sheetBackdrop" class="sheet-backdrop" role="dialog" aria-modal="true">
    <div class="sheet">
      <div class="sheet-head">
        <strong id="sheetTitle">Move to Album</strong>
        <button id="btnCloseSheet">Close</button>
      </div>
      <div class="sheet-search">
        <input id="sheetSearch" type="text" placeholder="Search albums by name, date, or type..." autocomplete="off" />
      </div>
      <div class="sheet-quick">
        <button id="btnSheetSkip">Skip / Unassigned (Home)</button>
        <button id="btnSheetNew" class="primary">+ New Album...</button>
      </div>
      <div id="sheetList" class="sheet-list"></div>
    </div>
  </div>

<script>
let STATE = null;
let ALBUMS = [];
let SKIPPED = [];
let PICKED = new Set();
let RECENT_ALBUMS = [];
let SHEET_PATHS = [];
let NEXT_NEW_ID = 1;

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
  return `${new Date(ts * 1000).toISOString().replace('T', ' ').slice(0, 19)} (${src || 'exif'})`;
}
function showBanner(msg, kind='ok') {
  const el = document.getElementById('banner');
  el.textContent = msg;
  el.className = `banner ${kind}`;
  el.style.display = 'block';
}
function findAndRemovePhoto(path) {
  for (const a of ALBUMS) {
    const idx = a.photos.findIndex(p => p.path === path);
    if (idx !== -1) return a.photos.splice(idx, 1)[0];
  }
  const sIdx = SKIPPED.findIndex(p => p.path === path);
  if (sIdx !== -1) return SKIPPED.splice(sIdx, 1)[0];
  return null;
}
function movePathsTo(paths, targetAlbumId) {
  if (!paths.length) return;
  for (const path of paths) {
    const item = findAndRemovePhoto(path);
    if (!item) continue;
    if (targetAlbumId === '__SKIP__') {
      item.reason = 'manual_skip';
      SKIPPED.push(item);
    } else {
      const dest = ALBUMS.find(a => a.album_id === targetAlbumId);
      if (dest) dest.photos.push(item);
    }
    PICKED.delete(path);
  }
  if (targetAlbumId !== '__SKIP__') {
    RECENT_ALBUMS = [targetAlbumId, ...RECENT_ALBUMS.filter(id => id !== targetAlbumId)].slice(0, 4);
  }
  closeSheet();
  render();
}
function createAlbumPrompt(prefillPaths=[]) {
  const name = prompt('Enter new album folder name:', `Custom_Album_${NEXT_NEW_ID}`);
  if (!name || !name.trim()) return;
  const id = `custom_${Date.now()}_${NEXT_NEW_ID++}`;
  ALBUMS.push({
    album_id: id,
    folder_name: name.trim().replace(/[\\/]/g, '_'),
    album_kind: 'event',
    date_range_label: 'manual',
    event_tag: null,
    enabled: true,
    photos: [],
  });
  if (prefillPaths.length) movePathsTo(prefillPaths, id);
  else render();
}
function openSheet(paths) {
  SHEET_PATHS = paths.slice();
  document.getElementById('sheetTitle').textContent =
    SHEET_PATHS.length === 1 ? 'Move 1 photo to Album' : `Move ${SHEET_PATHS.length} photos to Album`;
  const search = document.getElementById('sheetSearch');
  search.value = '';
  renderSheetList('');
  document.getElementById('sheetBackdrop').classList.add('open');
  setTimeout(() => search.focus(), 40);
}
function closeSheet() {
  document.getElementById('sheetBackdrop').classList.remove('open');
  SHEET_PATHS = [];
}
function renderSheetList(query) {
  const q = query.trim().toLowerCase();
  const list = document.getElementById('sheetList');
  const match = a => !q || a.folder_name.toLowerCase().includes(q) ||
    (a.album_kind || '').toLowerCase().includes(q) ||
    (a.date_range_label || '').toLowerCase().includes(q);
  const filtered = ALBUMS.filter(match);
  let html = '';

  if (!q && RECENT_ALBUMS.length) {
    const recents = RECENT_ALBUMS.map(id => ALBUMS.find(a => a.album_id === id)).filter(Boolean);
    if (recents.length) {
      html += '<div class="sheet-section-lbl">Recent</div>';
      for (const a of recents) {
        html += sheetItemHtml(a);
      }
    }
  }
  html += `<div class="sheet-section-lbl">${q ? 'Matches' : 'All Albums'} (${filtered.length})</div>`;
  for (const a of filtered) {
    html += sheetItemHtml(a);
  }
  if (!filtered.length) {
    html += '<div class="dim" style="padding:10px 4px;">No matching albums. Use <strong>+ New Album...</strong> above to create one.</div>';
  }
  list.innerHTML = html;
}
function sheetItemHtml(a) {
  const kindCls = ['trip','outing','event'].includes(a.album_kind) ? a.album_kind : 'event';
  return `
    <button type="button" class="sheet-item" data-target="${esc(a.album_id)}">
      <div>
        <div><strong>${esc(a.folder_name)}</strong></div>
        <div class="dim" style="font-size:11.5px;">${esc(a.date_range_label || '')} · ${a.photos.length} photo(s)</div>
      </div>
      <span class="pill ${kindCls}">${esc((a.album_kind || 'album').toUpperCase())}</span>
    </button>`;
}
function updatePickButtons() {
  const n = PICKED.size;
  const bMove = document.getElementById('btnBatchMove');
  const bClr = document.getElementById('btnClearPick');
  bMove.textContent = `Move ${n} Selected...`;
  bMove.disabled = n === 0;
  bClr.disabled = n === 0;
}
function togglePick(path, checked) {
  if (checked) PICKED.add(path);
  else PICKED.delete(path);
  const card = document.querySelector(`[data-card="${CSS.escape(path)}"]`);
  if (card) {
    card.classList.toggle('picked', PICKED.has(path));
    const chk = card.querySelector('input.photo-pick');
    if (chk) chk.checked = PICKED.has(path);
  }
  updatePickButtons();
}
function renderPhotoCard(item, reasonBadge) {
  const fname = item.path.split(/[/\\]/).pop();
  const badge = reasonBadge ? `<span class="pill skip">${esc(reasonBadge)}</span>` : '';
  const picked = PICKED.has(item.path);
  return `
    <div class="card ${picked ? 'picked' : ''}" data-card="${esc(item.path)}">
      <label class="card-chk" title="Select for batch move">
        <input type="checkbox" class="photo-pick" data-path="${esc(item.path)}" ${picked ? 'checked' : ''} />
      </label>
      <img class="photo-img" data-path="${esc(item.path)}" src="/thumb?path=${encodeURIComponent(item.path)}" alt="${esc(fname)}" loading="lazy" />
      <div class="card-body">
        <div class="fname">${esc(fname)} ${badge}</div>
        <div class="dim">${fmtBytes(item.size)} · ${esc(fmtTs(item.capture_ts, item.ts_source))}</div>
        <button type="button" class="move-chip" data-move-one="${esc(item.path)}">Move to Album ▾</button>
      </div>
    </div>`;
}
function render() {
  const plan = STATE.plan;
  const home = plan.home_info || {};
  const enabledAlbums = ALBUMS.filter(a => a.enabled && a.photos.length > 0);
  const inAlbumPhotos = enabledAlbums.reduce((acc, a) => acc + a.photos.length, 0);
  const totalProcessed = plan.summary?.total_photos ?? (ALBUMS.reduce((acc, a) => acc + a.photos.length, 0) + SKIPPED.length);
  const homeTxt = home.label ? `${home.label} (${home.source}, ${home.radius_km} km radius)` : 'Auto-detect / not set';

  document.getElementById('toolbarSummary').textContent =
    `${enabledAlbums.length} suggested album(s) · ${inAlbumPhotos} photo(s)`;
  document.getElementById('btnCopy').disabled = inAlbumPhotos === 0;
  document.getElementById('btnMove').disabled = inAlbumPhotos === 0;
  document.getElementById('btnUndo').disabled = !STATE.has_manifest;
  updatePickButtons();

  let html = `
    <div class="header">
      <h1>SnapSort — Trip &amp; Event Album Organizer</h1>
      <div class="folder-bar">
        <input id="folderInput" class="folder-input" type="text" value="${esc(plan.input_dir || STATE.default_dir || '')}" placeholder="Folder to sort (defaults to DCIM on phones)..." />
        <input id="homeInput" class="home-input" type="text" value="${esc(home.source === 'query' && home.label ? home.label : '')}" placeholder="Home city (blank = auto)" />
        <button id="btnBrowse">Browse...</button>
        <button id="btnSortFolder" class="primary">Sort Folder</button>
      </div>
      <div class="dim" style="margin-top:6px;">Home: <code>${esc(homeTxt)}</code> · Output: <code>${esc(plan.album_output_dir)}</code></div>
      <div class="stats-row-label">Library</div>
      <div class="stats-grid">
        <div class="stat-box">
          <div class="stat-label">Processed</div>
          <div class="stat-value">${totalProcessed}</div>
          <div class="stat-sub">photo(s) scanned${plan.summary?.elapsed_sec != null ? ' · took ' + fmtDuration(plan.summary.elapsed_sec) : ''}</div>
        </div>
      </div>
      <div class="stats-row-label">Album Suggestions</div>
      <div class="stats-grid">
        <div class="stat-box accent">
          <div class="stat-label">Suggested Albums</div>
          <div class="stat-value">${enabledAlbums.length}</div>
          <div class="stat-sub">Rename folders inline or toggle</div>
        </div>
        <div class="stat-box">
          <div class="stat-label">Photos in Albums</div>
          <div class="stat-value">${inAlbumPhotos}</div>
          <div class="stat-sub">assigned to active albums</div>
        </div>
        <div class="stat-box">
          <div class="stat-label">Skipped</div>
          <div class="stat-value">${SKIPPED.length}</div>
          <div class="stat-sub">home / casual / unassigned</div>
        </div>
      </div>
    </div>`;

  for (const a of ALBUMS) {
    const kindCls = ['trip','outing','event'].includes(a.album_kind) ? a.album_kind : 'event';
    const evBadge = a.event_tag ? `<span class="pill event">${esc(a.event_tag)}</span>` : '';
    html += `
      <div class="group ${a.enabled ? '' : 'disabled-alb'}">
        <div class="group-head">
          <div class="alb-title-row">
            <input type="checkbox" class="alb-toggle" data-alb="${esc(a.album_id)}" ${a.enabled ? 'checked' : ''} title="Include this album" />
            <input type="text" class="alb-name-input" data-alb="${esc(a.album_id)}" value="${esc(a.folder_name)}" />
            <span class="pill ${kindCls}">${esc((a.album_kind || 'album').toUpperCase())}</span>
            ${evBadge}
          </div>
          <span class="dim">${esc(a.date_range_label || '')} · ${a.photos.length} photo(s)</span>
        </div>
        <div class="photos">${a.photos.map(it => renderPhotoCard(it, null)).join('') || '<div class="dim">Empty album — click Move to Album on any photo to assign it here.</div>'}</div>
      </div>`;
  }

  html += `
    <div class="group">
      <div class="group-head">
        <h2>Skipped / Home / Unassigned Photos (${SKIPPED.length})</h2>
        <span class="dim">Casual home photos &amp; unassigned items — tap checkboxes or <strong>Move to Album ▾</strong> to pull in</span>
      </div>
      <div class="photos">${SKIPPED.map(it => renderPhotoCard(it, it.reason || 'skipped')).join('') || '<div class="dim">No skipped photos.</div>'}</div>
    </div>`;

  document.getElementById('app').innerHTML = html;
}

async function loadState() {
  const res = await fetch('/api/state');
  STATE = await res.json();
  ALBUMS = (STATE.plan.albums || []).map(a => ({
    ...a,
    enabled: a.enabled !== false,
    photos: (a.photos || []).map(p => typeof p === 'string' ? {path: p, size: 0} : {...p}),
  }));
  SKIPPED = (STATE.plan.skipped_photos || []).map(p => ({...p}));
  PICKED.clear();
  render();
}

async function applyAlbums(mode) {
  const active = ALBUMS.filter(a => a.enabled && a.photos.length > 0);
  if (!active.length) return;
  const totalPhotos = active.reduce((s, a) => s + a.photos.length, 0);
  if (!confirm(`${mode === 'move' ? 'Move' : 'Copy'} ${totalPhotos} photo(s) into ${active.length} album folder(s)?`)) return;
  try {
    const res = await fetch('/api/apply', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({albums: ALBUMS, mode}),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || 'Failed to organize albums');
    showBanner(`${mode === 'move' ? 'Moved' : 'Copied'} ${data.applied} photo(s), skipped ${data.skipped}. Manifest: ${data.manifest_path}`, 'ok');
    STATE.has_manifest = true;
    render();
  } catch (err) {
    showBanner(String(err), 'err');
  }
}

document.getElementById('btnNewAlbum').onclick = () => createAlbumPrompt([]);
document.getElementById('btnBatchMove').onclick = () => { if (PICKED.size) openSheet(Array.from(PICKED)); };
document.getElementById('btnClearPick').onclick = () => { PICKED.clear(); render(); };
document.getElementById('btnCopy').onclick = () => applyAlbums('copy');
document.getElementById('btnMove').onclick = () => applyAlbums('move');
document.getElementById('btnUndo').onclick = async () => {
  if (!confirm('Undo the last album copy/move action?')) return;
  try {
    const res = await fetch('/api/undo', {method: 'POST'});
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || 'Undo failed');
    showBanner(`Undid ${data.restored} file(s); skipped ${data.skipped}.`, 'ok');
  } catch (err) {
    showBanner(String(err), 'err');
  }
};

document.getElementById('btnCloseSheet').onclick = closeSheet;
document.getElementById('sheetBackdrop').addEventListener('click', (ev) => {
  if (ev.target.id === 'sheetBackdrop') closeSheet();
});
document.getElementById('sheetSearch').addEventListener('input', (ev) => renderSheetList(ev.target.value));
document.getElementById('btnSheetSkip').onclick = () => movePathsTo(SHEET_PATHS, '__SKIP__');
document.getElementById('btnSheetNew').onclick = () => {
  const paths = SHEET_PATHS.slice();
  closeSheet();
  createAlbumPrompt(paths);
};
document.getElementById('sheetList').addEventListener('click', (ev) => {
  const btn = ev.target.closest('button.sheet-item');
  if (!btn) return;
  movePathsTo(SHEET_PATHS, btn.dataset.target);
});

document.getElementById('app').addEventListener('change', (ev) => {
  const pick = ev.target.closest('input.photo-pick');
  if (pick) { togglePick(pick.dataset.path, pick.checked); return; }
  const chk = ev.target.closest('input.alb-toggle');
  if (chk) {
    const a = ALBUMS.find(x => x.album_id === chk.dataset.alb);
    if (a) { a.enabled = chk.checked; render(); }
    return;
  }
  const inp = ev.target.closest('input.alb-name-input');
  if (inp) {
    const a = ALBUMS.find(x => x.album_id === inp.dataset.alb);
    if (a && inp.value.trim()) { a.folder_name = inp.value.trim(); render(); }
  }
});

document.getElementById('app').addEventListener('click', async (ev) => {
  const moveBtn = ev.target.closest('button.move-chip');
  if (moveBtn) { openSheet([moveBtn.dataset.moveOne]); return; }
  const img = ev.target.closest('img.photo-img');
  if (img) {
    const p = img.dataset.path;
    togglePick(p, !PICKED.has(p));
    return;
  }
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
  if (ev.target.id === 'btnSortFolder') {
    const inp = document.getElementById('folderInput');
    const homeInp = document.getElementById('homeInput');
    const folder = inp ? inp.value.trim() : '';
    if (!folder) { showBanner('Please enter or browse a folder path first.', 'err'); return; }
    ev.target.disabled = true;
    showBanner(`Running SnapSort on ${folder} ...`, 'ok');
    try {
      const res = await fetch('/api/sort', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({folder, home: homeInp ? homeInp.value.trim() : ''}),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'SnapSort failed');
      showBanner(`SnapSort finished: ${data.total_albums} album(s), ${data.photos_in_albums} photo(s) grouped, ${data.skipped_photos} skipped.`, 'ok');
      await loadState();
    } catch (err) {
      showBanner(String(err), 'err');
      ev.target.disabled = false;
    }
  }
});

loadState();
</script>
</body>
</html>
"""


class _AlbumUIState:
    def __init__(self, plan_path: Path | None, manifest_path: Path | None) -> None:
        self.base_dir = Path(__file__).resolve().parent.parent
        self.plan_path: Path | None = plan_path.resolve() if plan_path else None
        if manifest_path is not None:
            self.manifest_path: Path | None = manifest_path.resolve()
        elif self.plan_path is not None:
            self.manifest_path = self.plan_path.with_name("albums_manifest.json")
        else:
            self.manifest_path = None
        if self.plan_path is not None and self.plan_path.exists():
            self.plan: dict[str, Any] = json.loads(self.plan_path.read_text(encoding="utf-8"))
        else:
            self.plan = {
                "version": 1,
                "input_dir": "",
                "album_output_dir": "",
                "home_info": {"label": None, "source": "auto", "radius_km": 10.0},
                "summary": {"total_photos": 0, "total_albums": 0, "photos_in_albums": 0, "skipped_photos": 0},
                "albums": [],
                "skipped_photos": [],
            }
        self.thumb_cache: dict[str, bytes] = {}
        self.lock = threading.Lock()

    def reload_plan(self, new_plan_path: Path) -> None:
        self.plan_path = new_plan_path.resolve()
        self.manifest_path = self.plan_path.with_name("albums_manifest.json")
        self.plan = json.loads(self.plan_path.read_text(encoding="utf-8"))
        with self.lock:
            self.thumb_cache.clear()

    def allowed_paths(self) -> set[str]:
        allowed: set[str] = set()
        for a in self.plan.get("albums", []):
            for p in a.get("photos", []):
                allowed.add(str(Path(p["path"] if isinstance(p, dict) else p).resolve()))
        for p in self.plan.get("skipped_photos", []):
            allowed.add(str(Path(p["path"] if isinstance(p, dict) else p).resolve()))
        return allowed

    def get_thumbnail(self, raw_path: str) -> bytes | None:
        resolved = str(Path(raw_path).resolve())
        if resolved not in self.allowed_paths() or not Path(resolved).exists():
            return None
        with self.lock:
            cached = self.thumb_cache.get(resolved)
            if cached is not None:
                return cached
        _ensure_heif_support()
        from PIL import Image, ImageOps

        with Image.open(resolved) as img:
            img = ImageOps.exif_transpose(img).convert("RGB")
            img.thumbnail((340, 340), Image.Resampling.BILINEAR)
            buf = BytesIO()
            img.save(buf, format="JPEG", quality=80)
            data = buf.getvalue()
        with self.lock:
            self.thumb_cache[resolved] = data
        return data


class _SingleBindHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = False


def create_album_server(
    plan_path: Path | str | None = None,
    host: str = "127.0.0.1",
    port: int = 8766,
    manifest_path: Path | str | None = None,
) -> ThreadingHTTPServer:
    plan_file = Path(plan_path).resolve() if plan_path else None
    mf_path = Path(manifest_path).resolve() if manifest_path else (plan_file.parent / "albums_manifest.json" if plan_file else None)
    state = _AlbumUIState(plan_file, mf_path)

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
                body = _ALBUM_UI_HTML.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if parsed.path == "/api/state":
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "plan": state.plan,
                        "default_dir": default_photo_dir(state.plan.get("input_dir")),
                        "has_manifest": bool(state.manifest_path and state.manifest_path.exists()),
                        "manifest_path": str(state.manifest_path) if state.manifest_path else "",
                    },
                )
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
            if parsed.path == "/api/sort":
                try:
                    import argparse
                    from .cli import _cmd_albums

                    length = int(self.headers.get("Content-Length") or "0")
                    body = json.loads(self.rfile.read(length).decode("utf-8"))
                    folder = str(body.get("folder") or "").strip()
                    home = str(body.get("home") or "").strip() or None
                    target = Path(folder).resolve()
                    if not target.is_dir():
                        self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Folder does not exist: {target}"})
                        return
                    slug = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in target.name).strip("_") or "sort"
                    out_dir = (state.plan_path.parent.parent if state.plan_path else state.base_dir) / f"output_snapsort_{slug}"
                    ns = argparse.Namespace(
                        input_dir=str(target),
                        out=str(out_dir),
                        album_out=None,
                        config=None,
                        cache=None,
                        home=home,
                        home_lat=None,
                        home_lon=None,
                        home_radius_km=None,
                        trip_gap_hours=None,
                        trip_radius_km=None,
                        allow_fallback=False,
                        ui=False,
                        port=8766,
                        no_browser=True,
                    )
                    rc = _cmd_albums(ns)
                    if rc != 0:
                        self._send_json(HTTPStatus.BAD_REQUEST, {"error": "SnapSort failed. Check folder contents."})
                        return
                    state.reload_plan(out_dir / "albums_plan.json")
                    s = state.plan.get("summary", {})
                    self._send_json(
                        HTTPStatus.OK,
                        {
                            "total_albums": s.get("total_albums", 0),
                            "photos_in_albums": s.get("photos_in_albums", 0),
                            "skipped_photos": s.get("skipped_photos", 0),
                            "plan_path": str(state.plan_path),
                        },
                    )
                except Exception as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return
            if parsed.path == "/api/apply":
                try:
                    if not state.plan_path:
                        self._send_json(HTTPStatus.BAD_REQUEST, {"error": "No album plan loaded yet. Sort a folder first."})
                        return
                    length = int(self.headers.get("Content-Length") or "0")
                    body = json.loads(self.rfile.read(length).decode("utf-8"))
                    albums = body.get("albums") or []
                    mode = str(body.get("mode") or "copy")
                    out_dir = state.plan["album_output_dir"]
                    mf, applied, skipped = apply_albums_plan(
                        albums,
                        out_dir,
                        mode=mode,
                        manifest_path=state.manifest_path,
                        allowed_paths=state.allowed_paths(),
                    )
                    state.plan["albums"] = albums
                    state.plan_path.write_text(json.dumps(state.plan, indent=2), encoding="utf-8")
                    self._send_json(
                        HTTPStatus.OK,
                        {"applied": applied, "skipped": skipped, "manifest_path": str(mf)},
                    )
                except Exception as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return
            if parsed.path == "/api/undo":
                try:
                    if not state.manifest_path or not state.manifest_path.exists():
                        self._send_json(HTTPStatus.BAD_REQUEST, {"error": "No albums_manifest.json found."})
                        return
                    restored, skipped = undo_manifest(state.manifest_path)
                    self._send_json(HTTPStatus.OK, {"restored": restored, "skipped": skipped})
                except Exception as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return
            self.send_error(HTTPStatus.NOT_FOUND)

    return _SingleBindHTTPServer((host, port), Handler)


def serve_album_ui(
    plan_path: Path | str | None = None,
    host: str = "127.0.0.1",
    port: int = 8766,
    manifest_path: Path | str | None = None,
    open_browser: bool = True,
) -> None:
    server = create_album_server(plan_path, host=host, port=port, manifest_path=manifest_path)
    url = f"http://{host}:{server.server_address[1]}/"
    print(f"SnapSort Album Organizer UI running at {url}")
    print("Press Ctrl+C to stop.")
    if open_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping SnapSort UI server.")
    finally:
        server.server_close()
