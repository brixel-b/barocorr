"""Synthetic wells with a known barometric response, for testing and teaching."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .core import HPA_TO_M


def pressure(start="2025-01-01", days=200, freq="10min", seed=0, synoptic_hpa=8.0,
             s1_hpa=0.6, s2_hpa=0.47) -> pd.Series:
    """Synthetic station pressure (hPa): smoothed random weather + S1 and S2 atmospheric tides."""
    rng = np.random.default_rng(seed)
    t = pd.date_range(start, periods=int(days * 86400 / pd.Timedelta(freq).total_seconds()),
                      freq=freq, tz="UTC")
    n = len(t)
    dt_h = pd.Timedelta(freq).total_seconds() / 3600
    # AR(1) weather with ~2-day correlation time
    phi = np.exp(-dt_h / 48.0)
    e = rng.normal(0, synoptic_hpa * np.sqrt(1 - phi ** 2), n)
    w = np.zeros(n)
    for i in range(1, n):
        w[i] = phi * w[i - 1] + e[i]
    td = (t - t[0]).total_seconds().values / 86400
    tide = s1_hpa * np.cos(2 * np.pi * td - np.radians(80)) + s2_hpa * np.cos(4 * np.pi * td - np.radians(290))
    return pd.Series(965 + w + tide, index=t, name="p_hPa")


def impulse_response(kind="delayed", be0=0.9, tau_h=10.0, be_inf=0.0, K=96):
    """Hourly impulse response a_k whose cumulative sum (BRF) is
    -[be_inf + (be0 - be_inf) exp(-k/tau)] ('delayed', unconfined with a thick vadose zone)
    or -be0 at all lags ('instant', confined)."""
    k = np.arange(K + 1)
    if kind == "instant":
        B = -be0 * np.ones(K + 1)
    else:
        B = -(be_inf + (be0 - be_inf) * np.exp(-k / tau_h))
    return np.r_[B[0], np.diff(B)]


def well(p_hpa: pd.Series, a: np.ndarray, noise_m=0.002, trend_m_per_day=0.0005, seed=1,
         resolution_m=None) -> pd.Series:
    """Water level (m) responding to pressure through the hourly impulse response ``a``,
    plus a linear trend and white noise; optional quantisation (sensor resolution)."""
    rng = np.random.default_rng(seed)
    p = (p_hpa * HPA_TO_M).resample("1h").mean()
    x = (p - p.mean()).values
    K = len(a) - 1
    hb = np.array([np.dot(a[: min(K, i) + 1], x[i - np.arange(min(K, i) + 1)]) for i in range(len(x))])
    td = (p.index - p.index[0]).total_seconds().values / 86400
    h = 380.0 + trend_m_per_day * td + hb + rng.normal(0, noise_m, len(x))
    if resolution_m:
        h = np.round(h / resolution_m) * resolution_m
    return pd.Series(h, index=p.index, name="h_m")
