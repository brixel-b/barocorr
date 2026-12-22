"""
Step 0 of the pipeline: read raw data and build the intermediate files used by the
figure scripts (run from the WORK directory; run_all.py does this).

Outputs (pickles in WORK):
  series.pkl    raw logger series (dict of Series, logger units)
  baro.pkl      Cointrin station pressure (hPa, 10 min)
  et.pkl        theoretical Earth tide (areal strain, nstr) at the site, 30 min
  brf.pkl       barometric response functions (barocorr) in the structure used by the figures
  brf_results.pkl  full barocorr.BRFResult objects (incl. window-selection tables)
  detided.pkl   S1+S2 tide correction fitted outside the pumping test
  corrected.pkl barometrically corrected series around the pumping test
"""
import warnings

import numpy as np
import pandas as pd

import barocorr as bc
import config as C

warnings.filterwarnings("ignore", category=FutureWarning)

# ---------------------------------------------------------------- raw series
S = {}
for k, w in C.WELLS.items():
    d = pd.read_csv(w["file"], sep=";", encoding="utf-8-sig")
    d["time"] = pd.to_datetime(d.time, utc=True)
    s = d.set_index("time")["value"].astype(float).sort_index()
    s = s[~s.index.duplicated()]
    S[k] = s
    dt = s.index.to_series().diff().dt.total_seconds() / 60
    print(f"{k}: {d.val_id[0]} [{d.units[0]}] n={len(s)} {s.index[0]} → {s.index[-1]}, median step {dt.median():.0f} min")
pd.to_pickle(S, "series.pkl")

# ---------------------------------------------------------------- pressure
p = bc.read_meteoswiss(C.BARO_FILE, C.BARO_PARAM)
p.to_pickle("baro.pkl")
print(f"pressure: {p.index[0]} → {p.index[-1]}, {len(p)} values")

# ---------------------------------------------------------------- Earth tide
try:
    import pygtide
    pt = pygtide.pygtide()
    pt.predict(C.SITE["lat"], C.SITE["lon"], C.SITE["height"], C.ET_START, C.ET_HOURS, 1800,
               tidalcompo=6, poltidecor=0, lodtidecor=0)       # 6 = areal strain
    pt.results().to_pickle("et.pkl")
    print("Earth tide (areal strain) computed")
except Exception as e:                                            # pragma: no cover
    raise SystemExit(f"pygtide failed ({e}); install it with: pip install pygtide") from e

# ---------------------------------------------------------------- BRFs (barocorr)
pm = p * bc.HPA_TO_M
P = pm.resample("1h").mean()
dP = P.diff()
results = {}
for k, w in C.WELLS.items():
    h = S[k] * w["factor"]
    if w["valid"] is not None:
        h = bc.clean_series(h, w["valid"])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        r = bc.fit_brf(h, pm, K=C.BRF_K, K_max=C.BRF_K_MAX_HOURS, calib=C.CALIB[k],
                       max_step=C.BRF_MAX_STEP, label=w["label"])
        # always report what the data-driven window would be
        ra = bc.fit_brf(h, pm, K="auto", K_max=C.BRF_K_MAX_HOURS, calib=C.CALIB[k],
                        max_step=C.BRF_MAX_STEP, label=w["label"])
    for c in caught:
        print("  note:", c.message)
    results[k] = dict(used=r, auto=ra)
    print(r.summary())
    if C.BRF_K != "auto":
        print(f"  (data-driven window for {w['label']}: {ra.K * ra.step_hours:.0f} h)")
pd.to_pickle(results, "brf_results.pkl")

# structure expected by the figure scripts: common K (shorter responses zero-padded,
# which leaves the correction unchanged)
Kc = max(v["used"].K for v in results.values())
res = {}
for k, v in results.items():
    a = np.r_[v["used"].a, np.zeros(Kc - v["used"].K)]
    res[k] = dict(b=a, B=np.cumsum(a), r2=v["used"].r2, n=v["used"].n, K_own=v["used"].K)
pd.to_pickle(dict(res=res, P=P, dP=dP, K=Kc), "brf.pkl")

# ---------------------------------------------------------------- tide-only correction (S1+S2)
from tides import design   # noqa: E402

tp0, tp1 = pd.Timestamp(C.TEST_START, tz="UTC"), pd.Timestamp(C.TEST_STOP, tz="UTC")
F = {"S1": 1.0, "S2": 2.0}
out = {}
for k in ["C_a3c4", "A_9c5f", "P_ttn"]:
    w = C.WELLS[k]
    s = S[k] * w["factor"]
    if w["valid"] is not None:
        s = s[(s > w["valid"][0]) & (s < w["valid"][1])]
    cal = pd.concat([s["2025-11-01":"2026-01-26"], s["2026-03-12":"2026-04-30"]])
    c30 = cal.resample("30min").mean().dropna()
    T0, T1 = pd.Timestamp("2025-11-01", tz="UTC"), pd.Timestamp("2026-05-01", tz="UTC")
    X, nb, _ = design(c30.index, T0, T1, list(F.values()), kn=1.5)
    cc, *_ = np.linalg.lstsq(X, c30.values, rcond=None)
    amps = {n: round(np.hypot(*cc[nb + 2 * i: nb + 2 * i + 2]) * 1000, 2) for i, n in enumerate(F)}
    ww = s["2026-01-20":"2026-03-15"]
    Xw, _, _ = design(ww.index, T0, T1, list(F.values()), kn=1.5)
    tide = pd.Series(Xw[:, nb:] @ cc[nb:], ww.index)
    out[k] = dict(raw=ww, tide=tide, clean=ww - tide, amps=amps)
    print(f"tide fit {k}: {amps} (mm)")
pd.to_pickle(out, "detided.pkl")

# ---------------------------------------------------------------- barometric correction (test period)
Pf = P.interpolate(limit=6)
K = Kc
corr = {}
for k, r in res.items():
    hb = sum(r["b"][j] * Pf.shift(j) for j in range(K + 1))
    w = C.WELLS[k]
    s = S[k] * w["factor"]
    if w["valid"] is not None:
        s = s[(s > w["valid"][0]) & (s < w["valid"][1])]
    s = s["2026-01-05":"2026-03-20"]
    hbi = hb.reindex(hb.index.union(s.index)).interpolate("time").reindex(s.index)
    corr[k] = dict(raw=s, corr=s - hbi, hb=hbi)
    m = (s.index > tp0 + pd.Timedelta("2D")) & (s.index < tp1)
    hp = lambda x: (x - x.rolling("3D", center=True).mean())[m].std() * 1000
    print(f"{k}: <3-day noise during test raw {hp(s):.1f} mm → corrected {hp(s - hbi):.1f} mm")
pd.to_pickle(corr, "corrected.pkl")
print("prepare: done")
