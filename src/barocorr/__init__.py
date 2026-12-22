"""
barocorr — barometric correction of groundwater levels by regression deconvolution
=================================================================================

Estimates the barometric response function (BRF) of a well from co-located
water-level and atmospheric-pressure records, and removes the barometric
component from the water levels.

Method (Furbish 1991; Rasmussen & Crawford 1997; Spane 2002; Toll & Rasmussen 2007)
-----------------------------------------------------------------------------------
Hourly (or other regular step) first differences of water level are regressed on
current and lagged first differences of atmospheric pressure (both in metres of
water):

    dh(t) = sum_{k=0..K} a_k dp(t-k)  [+ sum_j c_j dET(t-j)]  + c0 + e(t)

    BRF(k) = sum_{j<=k} a_j            (step response, m/m, usually negative)
    BE(k)  = -BRF(k)                   (apparent barometric efficiency)

and the barometric component removed from the levels is

    h_baro(t) = sum_{k=0..K} a_k [p(t-k) - p_ref]
    h_corr(t) = h(t) - h_baro(t)

Site-specific lag window
------------------------
The length K of the response (the "memory" of the well/vadose-zone system) is
not fixed: it depends on local conditions (vadose-zone thickness and air
permeability, aquifer confinement, wellbore storage). With ``K='auto'``:

1. All candidate windows are fitted on the *same* rows (those valid for K_max),
   so the information criterion (BIC by default, or AIC) compares like with like.
2. A plateau diagnostic is computed on the K_max fit: BE_long is the mean BE over
   the second half of the window, and t_eq is the lag after which BE stays within
   max(plateau_tol, plateau_z * se) of BE_long (se = HAC standard error of the
   cumulative BRF, which grows with lag because the BRF is a running sum).
3. Blocked cross-validation (default, ``select='cv'``): the calibration rows are split
   into ``n_folds`` contiguous blocks; for every candidate window the BRF is fitted on
   the other blocks and used to correct the held-out block. The score is the RMS of the
   corrected *levels* after high-pass filtering (periods < ``cv_highpass``), i.e. the
   barometric noise left after correction, out of sample. K is the shortest window whose
   score is within ``cv_tol`` (2 %) of the best one.
   Alternatives: ``select='bic'`` (information criterion on the differenced regression;
   tends to truncate the slow tail) or ``select='plateau'`` (max of BIC choice and t_eq).
   Warnings flag a window shorter than t_eq, or no plateau within the first half of K_max.

Standard errors are Newey–West (HAC) errors, because regression residuals of
differenced water levels are autocorrelated; ordinary least-squares errors would
be too small.

Minimal use
-----------
>>> import barocorr as bc
>>> h = bc.read_series('well.csv', time_col='time', value_col='value', sep=';')
>>> p = bc.read_meteoswiss('ogd-smn_gve_t_recent.csv')          # hPa (local file), or
>>> p = bc.fetch_meteoswiss('GVE', start='2025-11-01')            # download (cached)
>>> res = bc.fit_brf(h, p * bc.HPA_TO_M, K='auto',
...                  calib=[('2026-01-01', '2026-01-26'), ('2026-03-12', '2026-10-30')])
>>> print(res.summary())
>>> h_corr = bc.correct(h, p * bc.HPA_TO_M, res)

Command line
------------
    barocorr --well well.csv --baro gve.csv --out corrected.csv \
        --calib 2026-01-01:2026-01-26 --calib 2026-03-12:2026-10-30 --plot brf.png

Units: water levels and pressure must be in the same length unit (metres of
water by default). Times are handled as UTC.
"""
from .core import (HPA_TO_M, BAR_TO_M, BRFResult, fit_brf, barometric_component, correct)
from .io import read_series, read_meteoswiss, clean_series
from .meteoswiss import fetch_meteoswiss, nearest_station, stations as meteoswiss_stations
from .plotting import plot_brf, set_style, COLORS
from . import tides, synthetic

__version__ = "0.2.0"
__all__ = ["HPA_TO_M", "BAR_TO_M", "BRFResult", "fit_brf", "barometric_component", "correct",
           "read_series", "read_meteoswiss", "clean_series", "fetch_meteoswiss", "nearest_station", "meteoswiss_stations", "plot_brf", "set_style", "COLORS", "tides", "synthetic"]
