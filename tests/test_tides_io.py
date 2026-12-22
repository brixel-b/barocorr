import numpy as np
import pandas as pd
import pytest
from pathlib import Path

import barocorr as bc

DATA = Path(__file__).resolve().parents[1] / "data" / "montfleury"


def test_fit_harmonics_recovers_lines():
    t = pd.date_range("2025-01-01", periods=60 * 48, freq="30min", tz="UTC")
    td = (t - t[0]).total_seconds().values / 86400
    x = 0.005 * np.cos(2 * np.pi * 2.0 * td - np.radians(60)) + 0.002 * np.cos(2 * np.pi * 1.932274 * td) \
        + 0.01 * td / 60 + np.random.default_rng(0).normal(0, 5e-4, len(t))
    out = bc.tides.fit_harmonics(pd.Series(x, t))
    assert out.loc["S2", "amplitude"] == pytest.approx(0.005, rel=0.05)
    assert out.loc["S2", "phase_deg"] == pytest.approx(60, abs=3)
    assert out.loc["M2", "amplitude"] == pytest.approx(0.002, rel=0.1)
    assert out.loc["O1", "snr"] < 3


@pytest.mark.skipif(not DATA.exists(), reason="Montfleury data not present")
def test_readers_montfleury():
    h = bc.read_series(DATA / "well_P_logger_019d72_pressure_bar.csv", sep=";", factor=bc.BAR_TO_M)
    assert h.index.tz is not None and 6.5 < h.median() < 7.5
    p = bc.read_meteoswiss(DATA / "cointrin_GVE_prestas0_2026.csv")
    assert 900 < p.median() < 1000 and p.index.tz is not None


@pytest.mark.skipif(not DATA.exists(), reason="Montfleury data not present")
def test_montfleury_unconfined_delayed_brf():
    h = bc.read_series(DATA / "well_A_logger_019f5d_head_m.csv", sep=";")
    h = bc.clean_series(h, (380, 383.5))
    p = bc.read_meteoswiss(DATA / "cointrin_GVE_prestas0_2026.csv") * bc.HPA_TO_M
    r = bc.fit_brf(h, p, K=72, calib=[("2026-01-01", "2026-01-27"), ("2026-03-12", "2026-10-31")], max_step=0.02)
    assert r.be[0] == pytest.approx(0.905, abs=0.01)     # value reported in the analysis
    assert abs(r.be[48]) < 0.1
