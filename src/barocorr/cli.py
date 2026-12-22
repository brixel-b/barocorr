"""Command-line interface: ``barocorr --well ... --baro ... --out ...``."""
from __future__ import annotations

import argparse

import pandas as pd

from .core import HPA_TO_M, fit_brf, correct
from .io import read_series, read_meteoswiss, clean_series
from .meteoswiss import fetch_meteoswiss
from .plotting import plot_brf

def _parse_windows(items):
    out = []
    for it in items or []:
        a, b = it.split(":", 1) if it.count(":") == 1 else it.split("/", 1)
        out.append((a, b))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="Barometric correction by regression deconvolution.")
    ap.add_argument("--well", required=True, help="water-level CSV (time,value)")
    ap.add_argument("--well-sep", default=None)
    ap.add_argument("--well-time-col", default="time")
    ap.add_argument("--well-value-col", default="value")
    ap.add_argument("--well-factor", type=float, default=1.0,
                    help="unit factor to metres of water (e.g. 10.1972 for bar)")
    ap.add_argument("--valid", default=None, help="valid range lo:hi (after factor)")
    ap.add_argument("--spike-tol", type=float, default=None, help="spike tolerance (m)")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--baro", help="pressure CSV (MeteoSwiss OGD or time,value)")
    g.add_argument("--baro-station", help="download pressure from this SwissMetNet station, e.g. GVE")
    ap.add_argument("--baro-format", choices=["meteoswiss", "csv"], default="meteoswiss")
    ap.add_argument("--baro-param", default="prestas0")
    ap.add_argument("--baro-unit", choices=["hPa", "m"], default="hPa")
    ap.add_argument("--freq", default="1h")
    ap.add_argument("--K", default="auto", help="'auto' or number of lag steps")
    ap.add_argument("--K-max-hours", type=float, default=168)
    ap.add_argument("--calib", action="append", help="fit window start:end (ISO), repeatable")
    ap.add_argument("--exclude", action="append", help="window to exclude start:end, repeatable")
    ap.add_argument("--max-step", type=float, default=0.02)
    ap.add_argument("--out", required=True, help="output CSV with raw, baro component, corrected")
    ap.add_argument("--brf-out", default=None, help="output CSV of the BRF table")
    ap.add_argument("--plot", default=None, help="PNG of the BRF")
    a = ap.parse_args(argv)

    h = read_series(a.well, a.well_time_col, a.well_value_col, sep=a.well_sep, factor=a.well_factor)
    if a.valid:
        lo, hi = map(float, a.valid.split(":"))
        h = clean_series(h, (lo, hi), spike_tol=a.spike_tol)
    elif a.spike_tol:
        h = clean_series(h, spike_tol=a.spike_tol)
    if a.baro_station:
        p = fetch_meteoswiss(a.baro_station, start=h.index[0] - pd.Timedelta(hours=a.K_max_hours + 24),
                             end=h.index[-1], param=a.baro_param)
        print(p.attrs.get("attribution", ""))
    else:
        p = read_meteoswiss(a.baro, a.baro_param) if a.baro_format == "meteoswiss" else read_series(a.baro)
    if a.baro_unit == "hPa":
        p = p * HPA_TO_M
    step_h = pd.Timedelta(a.freq).total_seconds() / 3600
    K = "auto" if a.K == "auto" else int(a.K)
    res = fit_brf(h, p, K=K, K_max=int(round(a.K_max_hours / step_h)), freq=a.freq,
                  calib=_parse_windows(a.calib), exclude=_parse_windows(a.exclude),
                  max_step=a.max_step, label=a.well)
    print(res.summary())
    print(res.criterion_table.to_string(index=False))
    hc, hb = correct(h, p, res, return_component=True)
    pd.DataFrame({"h_raw": h, "h_baro": hb, "h_corr": hc}).to_csv(a.out, index_label="time_utc")
    if a.brf_out:
        res.to_frame().to_csv(a.brf_out, index=False)
    if a.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plot_brf({a.well: res})
        plt.tight_layout()
        plt.savefig(a.plot, dpi=200)

