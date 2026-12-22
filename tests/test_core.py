"""Tests on synthetic wells with a known barometric response."""
import numpy as np
import pandas as pd
import pytest

import barocorr as bc
from barocorr import synthetic as syn


@pytest.fixture(scope="module")
def pressure():
    return syn.pressure(days=150, seed=3)


def _hp_std(s, win="5D"):
    s = s.resample("1h").mean()
    return float((s - s.rolling(win, center=True, min_periods=12).mean()).std())


def test_units():
    assert bc.HPA_TO_M == pytest.approx(0.0101972, rel=1e-5)
    assert bc.BAR_TO_M == pytest.approx(10.1972, rel=1e-5)


def test_instant_confined_response(pressure):
    a = syn.impulse_response("instant", be0=0.45)
    h = syn.well(pressure, a, noise_m=0.001)
    r = bc.fit_brf(h, pressure * bc.HPA_TO_M, K="auto")
    assert r.K <= 3                                   # no memory -> (near) zero window
    assert r.be[0] == pytest.approx(0.45, abs=0.02)
    assert r.be[-1] == pytest.approx(0.45, abs=0.03)


def test_delayed_unconfined_response(pressure):
    a = syn.impulse_response("delayed", be0=0.9, tau_h=10, be_inf=0.0, K=96)
    h = syn.well(pressure, a, noise_m=0.002)
    r = bc.fit_brf(h, pressure * bc.HPA_TO_M, K="auto")
    true_be = -np.cumsum(a)
    assert 24 <= r.K * r.step_hours <= 96               # covers the transient (~3 tau)
    for k in (0, 6, 12, 24):
        assert r.be[k] == pytest.approx(true_be[k], abs=0.04)
    assert r.t_half_h == pytest.approx(10 * np.log(2), abs=2.5)


def test_fixed_window_and_frame(pressure):
    a = syn.impulse_response("delayed", be0=0.8, tau_h=6, K=72)
    h = syn.well(pressure, a)
    r = bc.fit_brf(h, pressure * bc.HPA_TO_M, K=48)
    df = r.to_frame()
    assert len(df) == 49 and set(df.columns) >= {"lag_h", "BE", "se"}
    assert np.all(r.se_brf >= 0)
    assert "K = 48" in r.summary()


def test_correction_removes_barometric_noise(pressure):
    a = syn.impulse_response("delayed", be0=0.9, tau_h=10, K=96)
    h = syn.well(pressure, a, noise_m=0.001, trend_m_per_day=0.0)
    p = pressure * bc.HPA_TO_M
    r = bc.fit_brf(h, p, K="auto")
    hc = bc.correct(h, p, r)
    assert _hp_std(hc) < 0.25 * _hp_std(h)
    # a single constant factor is worse than the delayed response
    const = h - (-r.be[0]) * (p.resample("1h").mean() - p.mean()).reindex(h.index)
    assert _hp_std(hc) < _hp_std(const)


def test_calibration_windows_exclude_disturbance(pressure):
    a = syn.impulse_response("delayed", be0=0.9, tau_h=8, K=72)
    h = syn.well(pressure, a, noise_m=0.001)
    # add a 20-day "pumping test" drawdown that must not leak into the BRF
    t0, t1 = h.index[2000], h.index[2480]
    m = (h.index >= t0) & (h.index < t1)
    tt = (h.index[m] - t0).total_seconds() / 86400
    h2 = h.copy(); h2[m] -= 0.05 * np.log1p(tt * 24)
    p = pressure * bc.HPA_TO_M
    calib = [(str(h.index[0]), str(t0)), (str(t1 + pd.Timedelta("2D")), str(h.index[-1]))]
    r = bc.fit_brf(h2, p, K=48, calib=calib)
    assert r.be[0] == pytest.approx(0.9, abs=0.04)


def test_earth_tide_terms(pressure):
    a = syn.impulse_response("instant", be0=0.4)
    h = syn.well(pressure, a, noise_m=0.0005)
    td = (h.index - h.index[0]).total_seconds() / 86400
    et = pd.Series(30 * np.cos(2 * np.pi * 1.932274 * td) + 20 * np.cos(2 * np.pi * 0.929536 * td), index=h.index)
    h = h + 2e-5 * et                                 # 0.02 mm per nstr
    r = bc.fit_brf(h, pressure * bc.HPA_TO_M, K=6, et=et, et_lags=1)
    assert r.et_coef is not None and r.et_coef.sum() == pytest.approx(2e-5, rel=0.1)
    assert r.be[0] == pytest.approx(0.4, abs=0.02)


def test_selection_modes(pressure):
    a = syn.impulse_response("delayed", be0=0.9, tau_h=10, K=96)
    h = syn.well(pressure, a)
    p = pressure * bc.HPA_TO_M
    for sel in ("cv", "bic", "plateau"):
        r = bc.fit_brf(h, p, K="auto", select=sel)
        assert 0 <= r.K <= 168
        assert {"cv_rmse", "crit"} <= set(r.criterion_table.columns)
    with pytest.raises(ValueError):
        bc.fit_brf(h, p, K="auto", select="nope")
