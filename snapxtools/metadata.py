from __future__ import annotations

import math
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Common camera & phone filename timestamp patterns (YYYYMMDD + HHMMSS)
_FILENAME_PATTERNS: list[re.Pattern[str]] = [
    re.compile(
        r"(?<!\d)(?P<y>(?:19|20)\d{2})[-_]?(?P<mo>0[1-9]|1[0-2])[-_]?(?P<d>0[1-9]|[12]\d|3[01])"
        r"[-_ T](?P<h>[01]\d|2[0-3])[-_.]?(?P<mi>[0-5]\d)[-_.]?(?P<s>[0-5]\d)(?:[-_.]?(?P<ms>\d{1,3}))?(?!\d)"
    ),
    re.compile(
        r"(?<!\d)(?P<y>(?:19|20)\d{2})(?P<mo>0[1-9]|1[0-2])(?P<d>0[1-9]|[12]\d|3[01])"
        r"(?P<h>[01]\d|2[0-3])(?P<mi>[0-5]\d)(?P<s>[0-5]\d)(?!\d)"
    ),
]

# EXIF tag IDs (avoid importing PIL.ExifTags unless needed)
_TAG_DATETIME = 0x0132
_TAG_EXIF_IFD = 0x8769
_TAG_GPS_IFD = 0x8825
_TAG_DATETIME_ORIGINAL = 0x9003
_TAG_DATETIME_DIGITIZED = 0x9004
_TAG_SUBSEC_ORIGINAL = 0x9291
_TAG_SUBSEC_DIGITIZED = 0x9292
_TAG_FNUMBER = 0x829D
_TAG_FOCAL_LENGTH = 0x920A


@dataclass
class PhotoMetadata:
    capture_ts: float | None
    ts_source: str  # 'exif' | 'filename' | 'none'
    gps_lat: float | None
    gps_lon: float | None
    f_number: float | None = None
    focal_length: float | None = None


def parse_exif_datetime(raw: str | None, subsec: str | None = None) -> float | None:
    if not raw or not isinstance(raw, str):
        return None
    text = raw.strip().strip("\x00")
    if not text or text.startswith("0000:00:00"):
        return None
    for fmt in ("%Y:%m:%d %H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y:%m:%d %H:%M:%S.%f"):
        try:
            dt = datetime.strptime(text, fmt).replace(tzinfo=timezone.utc)
            ts = dt.timestamp()
            if subsec:
                digits = "".join(ch for ch in str(subsec) if ch.isdigit())
                if digits:
                    ts += float(f"0.{digits}")
            return ts
        except ValueError:
            continue
    return None


def parse_filename_datetime(path: Path | str) -> float | None:
    stem = Path(path).stem
    for pat in _FILENAME_PATTERNS:
        m = pat.search(stem)
        if not m:
            continue
        try:
            ms_raw = m.groupdict().get("ms")
            micro = int(ms_raw.ljust(3, "0")[:3]) * 1000 if ms_raw else 0
            dt = datetime(
                int(m.group("y")),
                int(m.group("mo")),
                int(m.group("d")),
                int(m.group("h")),
                int(m.group("mi")),
                int(m.group("s")),
                micro,
                tzinfo=timezone.utc,
            )
            return dt.timestamp()
        except ValueError:
            continue
    return None


def _rational_to_float(val: Any) -> float:
    if isinstance(val, tuple) and len(val) == 2:
        num, den = val
        return float(num) / float(den) if den else 0.0
    return float(val)


def _dms_to_decimal(dms: Any, ref: str | None) -> float | None:
    if not dms or len(dms) != 3:
        return None
    try:
        deg = _rational_to_float(dms[0])
        minutes = _rational_to_float(dms[1])
        sec = _rational_to_float(dms[2])
        dec = deg + minutes / 60.0 + sec / 3600.0
        if ref and str(ref).strip().upper() in ("S", "W"):
            dec = -dec
        if not math.isfinite(dec) or abs(dec) > 180.0:
            return None
        return dec
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def extract_metadata_from_exif(exif_obj: Any, path: Path | str) -> PhotoMetadata:
    """Extract capture timestamp and GPS coordinates from a Pillow Image.getexif() object."""
    capture_ts: float | None = None
    ts_source = "none"
    gps_lat: float | None = None
    gps_lon: float | None = None
    f_number: float | None = None
    focal_length: float | None = None

    if exif_obj:
        exif_ifd: dict[int, Any] = {}
        try:
            exif_ifd = exif_obj.get_ifd(_TAG_EXIF_IFD) or {}
        except Exception:
            exif_ifd = {}

        raw_fn = exif_ifd.get(_TAG_FNUMBER) or exif_obj.get(_TAG_FNUMBER)
        if raw_fn is not None:
            try:
                val = _rational_to_float(raw_fn)
                if math.isfinite(val) and 0.5 <= val <= 64.0:
                    f_number = val
            except Exception:
                pass
        raw_fl = exif_ifd.get(_TAG_FOCAL_LENGTH) or exif_obj.get(_TAG_FOCAL_LENGTH)
        if raw_fl is not None:
            try:
                val = _rational_to_float(raw_fl)
                if math.isfinite(val) and 1.0 <= val <= 2000.0:
                    focal_length = val
            except Exception:
                pass

        for dt_tag, sub_tag in (
            (_TAG_DATETIME_ORIGINAL, _TAG_SUBSEC_ORIGINAL),
            (_TAG_DATETIME_DIGITIZED, _TAG_SUBSEC_DIGITIZED),
        ):
            raw_dt = exif_ifd.get(dt_tag) or exif_obj.get(dt_tag)
            raw_sub = exif_ifd.get(sub_tag) or exif_obj.get(sub_tag)
            parsed = parse_exif_datetime(raw_dt, raw_sub)
            if parsed is not None:
                capture_ts = parsed
                ts_source = "exif"
                break

        if capture_ts is None:
            parsed = parse_exif_datetime(exif_obj.get(_TAG_DATETIME))
            if parsed is not None:
                capture_ts = parsed
                ts_source = "exif"

        gps_ifd: dict[int, Any] = {}
        try:
            gps_ifd = exif_obj.get_ifd(_TAG_GPS_IFD) or {}
        except Exception:
            gps_ifd = {}

        if gps_ifd:
            lat_ref = gps_ifd.get(1)
            lat_dms = gps_ifd.get(2)
            lon_ref = gps_ifd.get(3)
            lon_dms = gps_ifd.get(4)
            lat = _dms_to_decimal(lat_dms, lat_ref)
            lon = _dms_to_decimal(lon_dms, lon_ref)
            if lat is not None and lon is not None and abs(lat) <= 90.0:
                gps_lat, gps_lon = lat, lon

    if capture_ts is None:
        fn_ts = parse_filename_datetime(path)
        if fn_ts is not None:
            capture_ts = fn_ts
            ts_source = "filename"

    return PhotoMetadata(
        capture_ts=capture_ts,
        ts_source=ts_source,
        gps_lat=gps_lat,
        gps_lon=gps_lon,
        f_number=f_number,
        focal_length=focal_length,
    )


def haversine_meters(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6_371_000.0
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2.0) ** 2
    return 2.0 * r * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))
