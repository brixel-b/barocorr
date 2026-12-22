"""Automatic download of MeteoSwiss SwissMetNet data (Open Government Data, OGD).

MeteoSwiss publishes station data on ``data.geo.admin.ch`` (collection
``ch.meteoschweiz.ogd-smn``). For each station and time granularity there are:

* ``ogd-smn_<sta>_<g>_historical_<YYYY>-<YYYY>.csv``  one file per decade (completed years),
* ``ogd-smn_<sta>_<g>_recent.csv``                     1 January of the current year → yesterday,
* ``ogd-smn_<sta>_<g>_now.csv``                        the last day or so, updated continuously,

with ``<g>`` = ``t`` (10 min), ``h`` (hourly), ``d`` (daily), ``m``, ``y``. File names are
discovered from the STAC catalogue rather than hard-coded, with a fallback to the naming
scheme above. Downloads are cached on disk (``~/.cache/barocorr`` or ``$BAROCORR_CACHE``).

Data: © MeteoSwiss, Open Government Data — cite the source when you use them.

>>> import barocorr as bc
>>> p = bc.fetch_meteoswiss("GVE", start="2025-11-01", end="2026-12-20")   # hPa, 10 min, UTC
>>> bc.nearest_station(46.23, 6.08).head(3)
"""
from __future__ import annotations

import json
import math
import os
import re
import time
import urllib.request
from pathlib import Path

import pandas as pd

from .io import read_meteoswiss

BASE = "https://data.geo.admin.ch/ch.meteoschweiz.ogd-smn"
STAC = "https://data.geo.admin.ch/api/stac/v1/collections/ch.meteoschweiz.ogd-smn"
ATTRIBUTION = "Source: MeteoSwiss (Open Government Data, data.geo.admin.ch)"
_USER_AGENT = "barocorr (https://github.com/brixel-b/barocorr)"


# --------------------------------------------------------------------------- cache
def cache_dir() -> Path:
    d = Path(os.environ.get("BAROCORR_CACHE", Path.home() / ".cache" / "barocorr"))
    d.mkdir(parents=True, exist_ok=True)
    return d


def _download(url: str, dest: Path, max_age_h: float | None, timeout=120) -> Path:
    """Download ``url`` to ``dest`` unless a copy younger than ``max_age_h`` exists
    (``None`` = keep forever)."""
    if dest.exists() and dest.stat().st_size > 0:
        age_h = (time.time() - dest.stat().st_mtime) / 3600
        if max_age_h is None or age_h < max_age_h:
            return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    tmp.replace(dest)
    return dest


# ------------------------------------------------------------------------- catalogue
def station_files(station: str, granularity: str = "t", stac_url: str = STAC,
                  base_url: str = BASE) -> dict[str, str]:
    """``{file name: url}`` of the CSV data files of one station and granularity.

    Uses the STAC item of the station; if the catalogue cannot be read, falls back to the
    documented naming scheme (decades since 1980, recent, now)."""
    sta = station.lower()
    pat = re.compile(rf"ogd-smn_{sta}_{granularity}_(historical_\d{{4}}-\d{{4}}|recent|now)\.csv$")
    try:
        req = urllib.request.Request(f"{stac_url}/items/{sta}", headers={"User-Agent": _USER_AGENT})
        with urllib.request.urlopen(req, timeout=60) as r:
            item = json.load(r)
        files = {}
        for name, a in item.get("assets", {}).items():
            href = a.get("href", "")
            fname = href.rsplit("/", 1)[-1] or name
            if pat.search(fname):
                files[fname] = href
        if files:
            return files
    except Exception:                                    # catalogue unreachable or changed
        pass
    now = pd.Timestamp.now(tz="UTC")
    files = {}
    for d0 in range(1980, now.year + 1, 10):
        f = f"ogd-smn_{sta}_{granularity}_historical_{d0}-{d0 + 9}.csv"
        files[f] = f"{base_url}/{sta}/{f}"
    for k in ("recent", "now"):
        f = f"ogd-smn_{sta}_{granularity}_{k}.csv"
        files[f] = f"{base_url}/{sta}/{f}"
    return files


def _coverage(fname: str, now: pd.Timestamp):
    """Approximate UTC time span covered by a file, from its name."""
    m = re.search(r"historical_(\d{4})-(\d{4})", fname)
    if m:
        return pd.Timestamp(f"{m.group(1)}-01-01", tz="UTC"), pd.Timestamp(f"{int(m.group(2)) + 1}-01-01", tz="UTC")
    if fname.endswith("_recent.csv"):
        return pd.Timestamp(f"{now.year}-01-01", tz="UTC") - pd.Timedelta("1D"), now
    return now - pd.Timedelta("3D"), now + pd.Timedelta("1D")              # _now


# --------------------------------------------------------------------------- fetch
def _utc(x) -> pd.Timestamp:
    t = pd.Timestamp(x)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def fetch_meteoswiss(station: str = "GVE", start=None, end=None, param: str = "prestas0",
                     granularity: str = "t", refresh_hours: float = 12.0,
                     stac_url: str = STAC, base_url: str = BASE, verbose: bool = True) -> pd.Series:
    """Download (with caching) and return one SwissMetNet parameter for a period.

    Parameters
    ----------
    station : SwissMetNet abbreviation, e.g. 'GVE' (Genève-Cointrin). See :func:`nearest_station`.
    start, end : period (UTC, anything ``pd.Timestamp`` accepts). Default: everything available.
    param : parameter short name; default ``prestas0`` = station-level pressure QFE, hPa.
        Others: ``pp0qffs0`` (QFF), ``tre200s0`` (air temperature), ``rre150z0`` (precipitation)…
        (see the MeteoSwiss parameter metadata file).
    granularity : 't' (10 min, default), 'h' (hourly), 'd' (daily).
    refresh_hours : re-download 'recent'/'now' files older than this; historical files of
        completed decades are kept, the current decade's historical file is refreshed every 30 days.

    Returns a UTC-indexed Series (unit of the parameter, hPa for pressure) whose ``attrs``
    hold the station, parameter, source files and attribution.
    """
    now = pd.Timestamp.now(tz="UTC")
    t0 = _utc(start) if start is not None else pd.Timestamp("1900-01-01", tz="UTC")
    t1 = _utc(end) if end is not None else now
    files = station_files(station, granularity, stac_url, base_url)
    need = []
    for fname, url in sorted(files.items()):
        a, b = _coverage(fname, now)
        if a < t1 and b > t0:
            need.append((fname, url))
    if not need:
        raise ValueError(f"no {granularity}-files of station {station} cover {t0} – {t1}")

    parts, used = [], []
    cdir = cache_dir() / "meteoswiss" / station.lower()
    for fname, url in need:
        if "historical" in fname:
            y1 = int(re.search(r"-(\d{4})\.csv", fname).group(1))
            max_age = None if y1 < now.year else 24 * 30
        else:
            max_age = refresh_hours
        try:
            path = _download(url, cdir / fname, max_age)
        except Exception as e:                            # e.g. a decade file that does not exist
            if verbose:
                print(f"  skipped {fname}: {e}")
            continue
        s = read_meteoswiss(path, param)
        parts.append(s)
        used.append(fname)
        if verbose:
            print(f"  {fname}: {len(s)} values, {s.index.min()} → {s.index.max()}")
    if not parts:
        raise RuntimeError(f"could not download any file for station {station}")
    s = pd.concat(parts).sort_index()
    s = s[~s.index.duplicated(keep="last")]
    s = s[(s.index >= t0) & (s.index <= t1)]
    s.name = param
    s.attrs.update(station=station.upper(), param=param, granularity=granularity, files=used,
                   attribution=ATTRIBUTION)
    return s


# ------------------------------------------------------------------------ stations
def stations(base_url: str = BASE, refresh_days: float = 30.0) -> pd.DataFrame:
    """SwissMetNet station metadata (name, coordinates, station and barometer elevation…)."""
    path = _download(f"{base_url}/ogd-smn_meta_stations.csv", cache_dir() / "meteoswiss" / "ogd-smn_meta_stations.csv",
                     refresh_days * 24)
    return pd.read_csv(path, sep=";", encoding="latin1")


def nearest_station(lat: float, lon: float, n: int = 5, barometer_only: bool = True,
                    meta: pd.DataFrame | None = None, elevation_m: float | None = None) -> pd.DataFrame:
    """The ``n`` closest SwissMetNet stations to a point (WGS84), with distance (km) and,
    if ``barometer_only``, only stations that have a barometer.

    If ``elevation_m`` (site elevation) is given, the elevation difference to the barometer is
    reported: it only offsets pressure by ~0.12 hPa per metre, which cancels in the
    differenced regression, but large distances or relief differences reduce the coherence of
    short-period pressure changes — prefer the closest station at similar elevation.
    """
    m = (meta if meta is not None else stations()).copy()
    if barometer_only and "station_height_barometer_masl" in m:
        m = m[m["station_height_barometer_masl"].notna()]
    la = m["station_coordinates_wgs84_lat"].astype(float).map(math.radians)
    lo = m["station_coordinates_wgs84_lon"].astype(float).map(math.radians)
    p, q = math.radians(lat), math.radians(lon)
    d = 2 * 6371.0 * ((((la - p) / 2).map(math.sin) ** 2 +
                       math.cos(p) * la.map(math.cos) * ((lo - q) / 2).map(math.sin) ** 2) ** 0.5).map(math.asin)
    m["distance_km"] = d
    cols = ["station_abbr", "station_name", "distance_km", "station_height_masl", "station_height_barometer_masl",
            "station_coordinates_wgs84_lat", "station_coordinates_wgs84_lon", "station_data_since"]
    out = m.sort_values("distance_km")[[c for c in cols if c in m]].head(n).reset_index(drop=True)
    if elevation_m is not None and "station_height_barometer_masl" in out:
        out["dz_barometer_m"] = out["station_height_barometer_masl"] - elevation_m
    return out
