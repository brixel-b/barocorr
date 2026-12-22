"""
Site configuration for the Montfleury / Vieux-Bureau analysis.

Edit this file to apply the pipeline to other wells or another site. Everything
site-specific lives here: input files, sensor units, valid ranges, calibration
windows (periods used to fit the barometric response, which must exclude pumping
tests or other disturbances), pumping-test schedule, observation-well geometry,
and the barometric lag window.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parents[1] / "data" / "montfleury"
WORK = ROOT / "work"          # intermediate files (pickles), created by run_all.py
FIGS = ROOT / "figures"       # output figures

# --- atmospheric pressure (MeteoSwiss OGD, station Genève-Cointrin, 10-min, UTC) ------
BARO_FILE = DATA / "cointrin_GVE_prestas0_2026.csv"
BARO_PARAM = "prestas0"        # station-level pressure (QFE), hPa

# --- wells -------------------------------------------------------------------------
# key: short name used in the code (kept from the analysis: A_9c5f, B_654a, C_a3c4, P_ttn)
# factor: converts the logger value to metres of water (1 for heads in m, 10.1972 for bar)
# valid: plausible range after conversion (None = no filter)
WELLS = {
    "A_9c5f": dict(file=DATA / "well_A_logger_019f5d_head_m.csv", factor=1.0, valid=(380.0, 383.5),
                   label="A", logger="…019f5d", kind="head"),
    "B_654a": dict(file=DATA / "well_B_logger_74f836_head_m.csv", factor=1.0, valid=(380.0, 383.5),
                   label="B", logger="…74f836", kind="head"),
    "C_a3c4": dict(file=DATA / "well_C_logger_019d73_head_m.csv", factor=1.0, valid=(380.0, 383.5),
                   label="C", logger="…019d73", kind="head"),
    "P_ttn":  dict(file=DATA / "well_P_logger_019d72_pressure_bar.csv", factor=10.197, valid=None,
                   label="P", logger="…019d72", kind="raw pressure (bar → m)"),
}

# --- barometric response function -------------------------------------------------------
# BRF_K = 72        -> reproduces the figures sent (fixed 72-h window for all wells)
# BRF_K = "auto"    -> site-specific window per well, chosen from the data by blocked
#                      cross-validation (see barocorr.fit_brf); the run log reports it.
BRF_K = 72
BRF_K_MAX_HOURS = 168
BRF_MAX_STEP = 0.02            # m/h: hourly changes larger than this are left out of the fit
# Calibration windows (UTC, end exclusive): outside the pumping test, sensor handling
# and datum changes. B starts in March 2026.
CALIB = {
    "A_9c5f": [("2026-01-01", "2026-01-27"), ("2026-03-12", "2026-10-31")],
    "B_654a": [("2026-03-12", "2026-10-31")],
    "C_a3c4": [("2026-01-01", "2026-01-27"), ("2026-03-12", "2026-05-07"), ("2026-07-14", "2026-10-21")],
    "P_ttn":  [("2026-01-01", "2026-01-27"), ("2026-03-12", "2026-10-31")],
}

# --- Earth-tide prediction (pygtide / ETERNA) at the site ---------------------------------
SITE = dict(lat=46.23, lon=6.08, height=430.0)
ET_START, ET_HOURS = "2025-10-31", 24 * 368

# --- pumping test (Vieux-Bureau) -----------------------------------------------------------
TEST_START = "2026-01-28 09:00"   # UTC (10:00 local)
TEST_STOP = "2026-02-27 10:20"    # UTC (11:20 local)
Q_M3H = 72.0                      # constant rate assumed (flow not logged)
# Observation-well geometry: ASSUMED identification from drawdown magnitude
# (A = Emma Kammacher, P = OM Pharma PZ; distances and saturated thickness from the HGE report).
OBS = {
    "A_9c5f": dict(r=139.29, b=4.64, name="A (assumed Emma Kammacher)"),
    "P_ttn":  dict(r=224.5, b=5.27, name="P (assumed OM Pharma PZ)"),
}


def figpath(name: str) -> str:
    FIGS.mkdir(parents=True, exist_ok=True)
    return str(FIGS / name)
