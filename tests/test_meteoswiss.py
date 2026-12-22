"""fetch_meteoswiss against a local fake of the data.geo.admin.ch layout (no network)."""
import json
from pathlib import Path

import pandas as pd
import pytest

import barocorr as bc
from barocorr import meteoswiss as ms

DATA = Path(__file__).resolve().parents[1] / "data" / "montfleury" / "cointrin_GVE_prestas0_2026.csv"


@pytest.fixture()
def fake_server(tmp_path, monkeypatch):
    monkeypatch.setenv("BAROCORR_CACHE", str(tmp_path / "cache"))
    base = tmp_path / "base"; (base / "gve").mkdir(parents=True)
    d = pd.read_csv(DATA, sep=";", encoding="latin1")
    recent = d.iloc[:3000]                                          # Jan 2026
    hist = d.iloc[:3000].copy()                                     # pretend Jan 2025
    hist["reference_timestamp"] = (pd.to_datetime(hist.reference_timestamp, format="%d.%m.%Y %H:%M")
                                   - pd.DateOffset(years=1)).dt.strftime("%d.%m.%Y %H:%M")
    recent.to_csv(base / "gve" / "ogd-smn_gve_t_recent.csv", sep=";", index=False, encoding="latin1")
    hist.to_csv(base / "gve" / "ogd-smn_gve_t_historical_2020-2029.csv", sep=";", index=False, encoding="latin1")
    stac = tmp_path / "stac"; (stac / "items").mkdir(parents=True)
    assets = {f.name: {"href": f.as_uri()} for f in (base / "gve").iterdir()}
    assets["ogd-smn_gve_h_recent.csv"] = {"href": (base / "gve" / "ogd-smn_gve_h_recent.csv").as_uri()}  # other granularity
    (stac / "items" / "gve").write_text(json.dumps({"assets": assets}))
    meta = pd.DataFrame({"station_abbr": ["GVE", "NYO", "XXX"], "station_name": ["Genève / Cointrin", "Nyon / Changins", "no barometer"],
                         "station_height_masl": [411.0, 455.0, 400.0], "station_height_barometer_masl": [412.0, 456.0, None],
                         "station_coordinates_wgs84_lat": [46.247519, 46.401, 46.23], "station_coordinates_wgs84_lon": [6.127742, 6.228, 6.08],
                         "station_data_since": ["01.01.1753", "01.01.1958", "01.01.2000"]})
    return stac.as_uri(), base.as_uri(), meta


def test_station_files_from_catalogue(fake_server):
    stac, base, _ = fake_server
    f = ms.station_files("GVE", "t", stac_url=stac, base_url=base)
    assert set(f) == {"ogd-smn_gve_t_recent.csv", "ogd-smn_gve_t_historical_2020-2029.csv"}


def test_fetch_joins_files_and_caches(fake_server, monkeypatch):
    stac, base, _ = fake_server
    monkeypatch.setattr(ms.pd.Timestamp, "now", classmethod(lambda cls, tz=None: pd.Timestamp("2026-03-01", tz="UTC")))
    s = bc.fetch_meteoswiss("GVE", start="2025-01-05", end="2026-01-10", stac_url=stac, base_url=base, verbose=False)
    assert s.index.tz is not None and s.index.is_monotonic_increasing and not s.index.duplicated().any()
    assert s.index[0] >= pd.Timestamp("2025-01-05", tz="UTC") and s.index[-1] <= pd.Timestamp("2026-01-10", tz="UTC")
    assert (s.index.year == 2025).any() and (s.index.year == 2026).any()
    assert 900 < s.median() < 1000 and "MeteoSwiss" in s.attrs["attribution"]
    cached = list((ms.cache_dir() / "meteoswiss" / "gve").glob("*.csv"))
    assert len(cached) == 2


def test_fetch_fallback_without_catalogue(fake_server, monkeypatch):
    _, base, _ = fake_server
    monkeypatch.setattr(ms.pd.Timestamp, "now", classmethod(lambda cls, tz=None: pd.Timestamp("2026-03-01", tz="UTC")))
    s = bc.fetch_meteoswiss("GVE", start="2026-01-02", end="2026-01-03", stac_url="file:///nonexistent",
                            base_url=base, verbose=False)
    assert len(s) > 100                                       # recent file found by naming scheme


def test_nearest_station(fake_server):
    *_, meta = fake_server
    n = bc.nearest_station(46.23, 6.08, n=2, meta=meta, elevation_m=430)
    assert n.station_abbr.tolist() == ["GVE", "NYO"]           # station without barometer excluded
    assert n.distance_km.iloc[0] == pytest.approx(4.1, abs=0.5)
    assert n.dz_barometer_m.iloc[0] == pytest.approx(-18)
