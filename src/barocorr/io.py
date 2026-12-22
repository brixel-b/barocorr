"""Readers for logger CSV files and MeteoSwiss Open Government Data, and cleaning."""
from __future__ import annotations

import pandas as pd

# --------------------------------------------------------------------------- I/O
def read_series(path, time_col="time", value_col="value", sep=None, time_format=None,
                factor=1.0, encoding="utf-8-sig", tz="UTC") -> pd.Series:
    """Read a two-column (time, value) record from CSV into a UTC-indexed Series.

    ``factor`` converts units on reading (e.g. ``BAR_TO_M`` for a pressure sensor in bar).
    Naive timestamps are assumed to be in ``tz``.
    """
    d = pd.read_csv(path, sep=sep, engine="python", encoding=encoding)
    t = pd.to_datetime(d[time_col], format=time_format, utc=False)
    if t.dt.tz is None:
        t = t.dt.tz_localize(tz)
    s = pd.Series(pd.to_numeric(d[value_col], errors="coerce").values * factor,
                  index=t.dt.tz_convert("UTC"), name=value_col)
    s = s[~s.index.duplicated()].sort_index().dropna()
    return s


def read_meteoswiss(path, param="prestas0", encoding="latin1") -> pd.Series:
    """Read a MeteoSwiss Open Government Data SwissMetNet file (``ogd-smn_*_t_*.csv``).

    Default parameter ``prestas0`` = station-level air pressure (QFE), hPa, 10-min.
    MeteoSwiss OGD timestamps are UTC.
    """
    d = pd.read_csv(path, sep=";", encoding=encoding)
    t = pd.to_datetime(d["reference_timestamp"], format="%d.%m.%Y %H:%M", utc=True)
    s = pd.Series(pd.to_numeric(d[param], errors="coerce").values, index=t, name=param)
    return s[~s.index.duplicated()].sort_index().dropna()


def clean_series(s: pd.Series, valid_range=None, spike_window="6h", spike_tol=None) -> pd.Series:
    """Drop values outside ``valid_range`` (lo, hi) and isolated spikes that deviate
    more than ``spike_tol`` from a centred running median over ``spike_window``."""
    s = s.copy()
    if valid_range is not None:
        lo, hi = valid_range
        s = s[(s > lo) & (s < hi)]
    if spike_tol is not None:
        med = s.rolling(spike_window, center=True, min_periods=3).median()
        s = s[(s - med).abs() < spike_tol]
    return s


