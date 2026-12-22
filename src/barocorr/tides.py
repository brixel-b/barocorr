"""Tidal diagnostics: harmonic least squares with a smooth trend, amplitude spectra,
and theoretical Earth tides (via pygtide, optional).

Use these to check whether a well responds to Earth tides (lunar lines O1, M2, N2 —
no man-made source) and to the atmospheric tide (S2, ~12:00 solar period), which tells
you whether the aquifer behaves confined or unconfined at tidal periods.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.interpolate import BSpline

#: main tidal lines, cycles per day
LINES = {"Q1": 0.893244, "O1": 0.929536, "P1": 0.997262, "S1": 1.0, "K1": 1.002738,
         "N2": 1.895982, "M2": 1.932274, "S2": 2.0, "K2": 2.005476}
#: default set fitted by :func:`fit_harmonics` (resolvable with ~1 month of data)
DEFAULT = {k: LINES[k] for k in ("Q1", "O1", "S1", "N2", "M2", "S2")}


def _days(t, t0):
    return (t - t0).total_seconds().values / 86400.0


def design(t: pd.DatetimeIndex, t0, t1, freqs, knot_days=2.0):
    """Design matrix: cubic B-spline trend (knots every ``knot_days``) + cos/sin per frequency.

    Returns (X, number_of_trend_columns, time_in_days)."""
    td = _days(t, t0)
    T = (t1 - t0).total_seconds() / 86400.0
    knots = np.arange(0, T + knot_days, knot_days)
    k = 3
    tt = np.r_[[knots[0]] * k, knots, [knots[-1]] * k]
    nb = len(tt) - k - 1
    x = np.clip(td, 0, knots[-1])
    B = np.column_stack([BSpline(tt, np.eye(nb)[i], k)(x) for i in range(nb)])
    H = []
    for f in freqs:
        H += [np.cos(2 * np.pi * f * td), np.sin(2 * np.pi * f * td)]
    X = np.column_stack([B, np.array(H).T]) if H else B
    return X, nb, td


def fit_harmonics(s: pd.Series, freqs: dict | None = None, t0=None, t1=None, knot_days=2.0,
                  noise_band=True) -> pd.DataFrame:
    """Least-squares amplitude and phase of tidal lines, with a smooth trend fitted jointly.

    Works with gaps (no interpolation). Phase φ is defined by A·cos(2π f t − φ) with t in days
    since ``t0`` (00:00 UTC recommended). If ``noise_band``, the median amplitude at off-tidal
    frequencies (0.80–1.10 and 1.80–2.10 cpd) is returned as ``noise`` and ``snr``.
    """
    freqs = freqs or DEFAULT
    s = s.dropna()
    t0 = pd.Timestamp(t0) if t0 is not None else s.index[0].floor("D")
    t1 = pd.Timestamp(t1) if t1 is not None else s.index[-1].ceil("D")
    s = s[(s.index >= t0) & (s.index < t1)]
    X, nb, td = design(s.index, t0, t1, list(freqs.values()), knot_days)
    c, *_ = np.linalg.lstsq(X, s.values, rcond=None)
    res = s.values - X @ c
    rows = []
    for i, (n, f) in enumerate(freqs.items()):
        a, b = c[nb + 2 * i], c[nb + 2 * i + 1]
        rows.append(dict(line=n, freq_cpd=f, amplitude=np.hypot(a, b), phase_deg=np.degrees(np.arctan2(b, a))))
    out = pd.DataFrame(rows).set_index("line")
    if noise_band:
        fr = np.r_[np.linspace(0.80, 1.10, 61), np.linspace(1.80, 2.10, 61)]
        tid = np.array(list(LINES.values()) + [1.86455, 0.958])
        fr = fr[np.min(np.abs(fr[:, None] - tid[None, :]), 1) > 0.015]
        amps = []
        for f in fr:
            Xf = np.column_stack([np.cos(2 * np.pi * f * td), np.sin(2 * np.pi * f * td)])
            q, *_ = np.linalg.lstsq(Xf, res, rcond=None)
            amps.append(np.hypot(*q))
        out["noise"] = float(np.median(amps))
        out["snr"] = out["amplitude"] / out["noise"]
    out.attrs.update(t0=t0, n=len(s), resid_std=float(res.std()))
    return out


def amplitude_spectrum(s: pd.Series, freqs: np.ndarray, t0=None, t1=None, knot_days=2.0) -> pd.Series:
    """Least-squares amplitude spectrum of a (gappy) series after removing a smooth trend."""
    s = s.dropna()
    t0 = pd.Timestamp(t0) if t0 is not None else s.index[0].floor("D")
    t1 = pd.Timestamp(t1) if t1 is not None else s.index[-1].ceil("D")
    s = s[(s.index >= t0) & (s.index < t1)]
    X, nb, td = design(s.index, t0, t1, [], knot_days)
    c, *_ = np.linalg.lstsq(X, s.values, rcond=None)
    r = s.values - X @ c
    A = []
    for f in freqs:
        Xf = np.column_stack([np.cos(2 * np.pi * f * td), np.sin(2 * np.pi * f * td)])
        q, *_ = np.linalg.lstsq(Xf, r, rcond=None)
        A.append(np.hypot(*q))
    return pd.Series(A, index=freqs, name="amplitude")


def earth_tide(lat, lon, height, start, hours, step_s=1800, component="areal_strain") -> pd.Series:
    """Theoretical Earth tide at a site with pygtide (ETERNA PREDICT). Requires ``pip install pygtide``.

    component: 'areal_strain' (nstr, default), 'gravity' (nm/s²), 'volume_strain' (nstr).
    """
    import pygtide  # optional dependency
    comp = {"gravity": 1, "areal_strain": 6, "volume_strain": 7}[component]
    pt = pygtide.pygtide()
    pt.predict(lat, lon, height, pd.Timestamp(start).strftime("%Y-%m-%d"), int(hours), int(step_s),
               tidalcompo=comp, poltidecor=0, lodtidecor=0)
    d = pt.results()
    col = [c for c in d.columns if c.startswith("Signal")][0]
    return pd.Series(d[col].values, index=pd.to_datetime(d["UTC"], utc=True), name=component)
