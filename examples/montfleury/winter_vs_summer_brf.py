"""
Winter vs summer barometric response at Montfleury, and its effect on the pumping test.

1. Downloads Genève-Cointrin pressure (MeteoSwiss) from Oct 2025 (cached).
2. Fits the barometric response function (BRF) of wells A, B, C, P separately on
   winter (Nov 2025 – Jan 2026) and spring–autumn (Mar – Oct 2026) data, 72-h window.
3. Corrects the pumping test (28 Jan – 27 Feb 2026) of A and P with each BRF and compares
   the residual noise and the drawdown derivative.
4. Optional (--fit, needs ttim): refits a Neuman-type model to both corrections.

Run from the repository root:
    python examples/montfleury/winter_vs_summer_brf.py            # ~1 min
    python examples/montfleury/winter_vs_summer_brf.py --fit      # + model fits, ~2–3 min
Outputs go to out_winter_summer/ (figures, CSV tables).
"""
import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

import barocorr as bc

ap = argparse.ArgumentParser()
ap.add_argument("--fit", action="store_true", help="refit a Neuman-type model (needs ttim)")
ap.add_argument("--pressure-file", nargs="*", help="use local MeteoSwiss file(s) instead of downloading")
ap.add_argument("--out", default="out_winter_summer")
a = ap.parse_args()

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "montfleury"
OUT = Path(a.out); OUT.mkdir(exist_ok=True)
bc.set_style()
C = bc.COLORS
warnings.filterwarnings("ignore", category=UserWarning)

T0 = pd.Timestamp("2026-01-28 09:00", tz="UTC")      # pump on
T1 = pd.Timestamp("2026-02-27 10:20", tz="UTC")      # pump off
K = 72                                               # same window for both seasons (comparable)

WELLS = {   # file, factor to m, valid range, winter windows, spring–autumn windows
    "A": ("well_A_logger_019f5d_head_m.csv", 1.0, (380, 383.5),
          [("2025-11-01", "2026-01-27")], [("2026-03-12", "2026-10-31")]),
    "B": ("well_B_logger_74f836_head_m.csv", 1.0, (380, 383.5),
          [("2025-12-15", "2026-01-27")], [("2026-03-12", "2026-10-31")]),
    "C": ("well_C_logger_019d73_head_m.csv", 1.0, (380, 383.5),
          [("2025-11-01", "2026-01-27")], [("2026-03-12", "2026-05-07"), ("2026-07-14", "2026-10-21")]),
    "P": ("well_P_logger_019d72_pressure_bar.csv", bc.BAR_TO_M, None,
          [("2025-11-01", "2026-01-27")], [("2026-03-12", "2026-10-31")]),
}
SEASONS = {"winter (Nov–Jan)": 3, "spring–autumn (Mar–Oct)": 4}   # index in the tuple above

# ------------------------------------------------------------------ data
if a.pressure_file:
    p_hpa = pd.concat([bc.read_meteoswiss(f) for f in a.pressure_file]).sort_index()
    p_hpa = p_hpa[~p_hpa.index.duplicated()]
else:
    p_hpa = bc.fetch_meteoswiss("GVE", start="2025-10-20", end="2026-11-01")
p = p_hpa * bc.HPA_TO_M
print(f"pressure: {p.index[0]} → {p.index[-1]}  ({len(p)} values)")

heads = {}
for w, (f, fac, valid, *_) in WELLS.items():
    s = bc.read_series(DATA / f, sep=";", factor=fac)
    heads[w] = bc.clean_series(s, valid) if valid else s

# ------------------------------------------------------------------ 1) BRFs per season
res, rows = {}, []
for w, spec in WELLS.items():
    for season, i in SEASONS.items():
        try:
            r = bc.fit_brf(heads[w], p, K=K, calib=spec[i], max_step=0.02, label=f"{w} {season}")
        except Exception as e:                     # e.g. no pressure for the winter window
            print(f"  {w} {season}: not fitted ({e})"); continue
        res[(w, season)] = r
        rows.append(dict(well=w, season=season, n_hours=r.n, R2=r.r2, BE_0h=r.be[0], BE_6h=r.be[6],
                         BE_12h=r.be[12], BE_24h=r.be[24], BE_48h=r.be[48], se_0h=r.se_brf[0],
                         t_half_h=r.t_half_h))
tab = pd.DataFrame(rows)
tab.round(3).to_csv(OUT / "brf_by_season.csv", index=False)
print("\nBarometric efficiency by season (72-h window):")
print(tab.round(2).to_string(index=False))

lo = min(min(r.be - 2 * r.se_brf) for r in res.values()); hi = max(max(r.be + 2 * r.se_brf) for r in res.values())
ylim = (max(-0.6, lo - 0.03), min(1.4, hi + 0.03))
fig, axs = plt.subplots(2, 2, figsize=(10, 7), sharex=True, sharey=True)
for ax, w in zip(axs.flat, WELLS):
    for (season, ls) in zip(SEASONS, ["-", "--"]):
        r = res.get((w, season))
        if r is None:
            continue
        ax.plot(r.lags_h, r.be, ls, color=C[w], lw=1.4, label=f"{season} (n = {r.n} h)")
        ax.fill_between(r.lags_h, r.be - 2 * r.se_brf, r.be + 2 * r.se_brf, color=C[w], alpha=.12, lw=0)
    ax.axhline(0, color="0.6", lw=.6)
    ax.set_title(f"Well {w}"); ax.legend(loc="upper right")
    ax.set_xlim(0, 72); ax.set_ylim(*ylim); ax.set_xticks(range(0, 73, 12))
for ax in axs[1]: ax.set_xlabel("Lag (h)")
for ax in axs[:, 0]: ax.set_ylabel("BE = −BRF (±2 s.e.)")
fig.suptitle("Montfleury: barometric response in winter vs spring–autumn (Cointrin pressure, 72-h window)",
             x=0.01, ha="left", fontsize=10.5)
fig.savefig(OUT / "brf_winter_vs_summer.png")
plt.close(fig)

# ------------------------------------------------------------------ 2) pumping test corrected with each BRF
def drawdown(s):
    return s[T0 - pd.Timedelta("12h"):T0].median() - s

def logbin(t, s, n=12):
    e = 10 ** np.arange(np.log10(t.min()), np.log10(t.max()) + 1e-9, 1 / n)
    i = np.digitize(t, e); u = np.unique(i)
    return (np.array([np.exp(np.log(t[i == k]).mean()) for k in u]), np.array([np.median(s[i == k]) for k in u]))

def bourdet(t, s, L=0.3):
    lt = np.log(t); d = np.full_like(s, np.nan)
    for i in range(len(t)):
        l = np.where(lt <= lt[i] - L)[0]; r = np.where(lt >= lt[i] + L)[0]
        if len(l) and len(r):
            a_, b_ = l[-1], r[0]
            d1 = (s[i] - s[a_]) / (lt[i] - lt[a_]); d2 = (s[b_] - s[i]) / (lt[b_] - lt[i])
            d[i] = (d1 * (lt[b_] - lt[i]) + d2 * (lt[i] - lt[a_])) / (lt[b_] - lt[a_])
    return d

def pumping_phase(s):
    x = drawdown(s).dropna(); x = x[(x.index > T0 + pd.Timedelta("9min")) & (x.index < T1)]
    return logbin((x.index - T0).total_seconds().values / 86400, x.values)

corr, noise = {}, []
for w in ["A", "P"]:
    h = heads[w]["2026-01-20":"2026-03-12"]
    corr[(w, "raw")] = h
    for season in SEASONS:
        if (w, season) in res:
            corr[(w, season)] = bc.correct(heads[w], p, res[(w, season)])["2026-01-20":"2026-03-12"]
    m = lambda s: s[(s.index > T0 + pd.Timedelta("2D")) & (s.index < T1)]
    for key in [k for k in corr if k[0] == w]:
        s = corr[key]
        hp = (s - s.rolling("3D", center=True).mean())
        noise.append(dict(well=w, correction=key[1], noise_lt3d_mm=1000 * m(hp).std()))
noise = pd.DataFrame(noise)
noise.round(2).to_csv(OUT / "pumptest_noise.csv", index=False)
print("\nNoise < 3 days during the test (mm):")
print(noise.round(1).to_string(index=False))

styles = {"raw": ("0.6", ":", "raw"), "winter (Nov–Jan)": ("#1a5276", "-", "winter BRF"),
          "spring–autumn (Mar–Oct)": ("#d35400", "--", "spring–autumn BRF")}
fig, axs = plt.subplots(2, 2, figsize=(11, 7.5), gridspec_kw=dict(width_ratios=[1.3, 1]))
for r_, w in enumerate(["A", "P"]):
    ax = axs[r_, 0]
    for key, (col, ls, lab) in styles.items():
        if (w, key) in corr:
            ax.plot(drawdown(corr[(w, key)]) * 100, color=col, ls=ls, lw=.8, label=lab)
    for v in (T0, T1): ax.axvline(v, color="k", lw=.6, ls="--")
    ax.invert_yaxis(); ax.set_ylabel("Drawdown (cm)"); ax.set_title(f"Well {w}: drawdown")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b")); ax.legend(loc="lower left")
    ax = axs[r_, 1]
    for key, (col, ls, lab) in styles.items():
        if (w, key) not in corr:
            continue
        t, s = pumping_phase(corr[(w, key)]); ok = s > 1e-3
        ax.loglog(t[ok] * 24, s[ok], "o", ms=2.6, mfc="none", color=col)
        dv = bourdet(t, s); ok = dv > 0
        ax.loglog(t[ok] * 24, dv[ok], ls=ls, color=col, lw=1.3, label=f"{lab}: derivative")
    ax.set_xlim(0.1, 1000); ax.set_ylim(1e-3, 1); ax.set_xlabel("Time since pumping start (h)")
    ax.set_ylabel("s (o), ds/dln t (lines) (m)"); ax.set_title(f"Well {w}: diagnostic plot"); ax.legend(loc="upper left")
fig.suptitle("Vieux-Bureau pumping test corrected with the winter vs spring–autumn barometric response",
             x=0.01, ha="left", fontsize=10.5)
fig.savefig(OUT / "pumptest_winter_vs_summer.png")
plt.close(fig)

# ------------------------------------------------------------------ 3) optional model fits
if a.fit:
    import ttim
    from scipy.optimize import least_squares
    Q, TSTOP = 72 * 24.0, (T1 - T0).total_seconds() / 86400
    GEOM = {"A": (139.29, 4.64), "P": (224.5, 5.27)}         # ASSUMED identification, see data/README.md

    def model(q, r, b, t):
        lk, lsy, lss, lkz, c = q
        ml = ttim.Model3D(kaq=10 ** lk, z=np.linspace(0, -b, 7), Saq=[10 ** lsy] + [10 ** lss] * 5,
                          kzoverkh=10 ** lkz, phreatictop=True, tmin=1e-4, tmax=60)
        ttim.Well(ml, 0, 0, rw=0.104, tsandQ=[(0, Q), (TSTOP, 0)], layers=list(range(6)))
        ml.solve(silent=True)
        return -ml.head(r, 0, t).mean(0) + c * t

    fits = []
    for w in ["A", "P"]:
        r, b = GEOM[w]
        for key in ["raw", *SEASONS]:
            if (w, key) not in corr:
                continue
            t, s = pumping_phase(corr[(w, key)])
            f = lambda q: model(q, r, b, t) - s
            best = min((least_squares(f, [2.7, -1.0, -4.5, kz, 0.0], bounds=([1, -2.5, -7, -6, -0.01], [4, -0.3, -3, 0, 0.01]),
                                      x_scale="jac", diff_step=1e-3, max_nfev=300) for kz in (-3.5, -2.0, -0.5)),
                       key=lambda x: x.cost)
            q = best.x
            fits.append(dict(well=w, correction=key, T_m2s=10 ** q[0] * b / 86400, Sy=10 ** q[1],
                             KzKr=10 ** q[3], trend_mm_d=1000 * q[4], rmse_mm=1000 * np.sqrt(np.mean(best.fun ** 2))))
            print(f"  fitted {w} / {key}")
    fits = pd.DataFrame(fits)
    fits.to_csv(OUT / "neuman_fits.csv", index=False)
    print("\nNeuman-type fits (pumping phase):")
    print(fits.round(4).to_string(index=False))

print(f"\nOutputs in {OUT.resolve()}")
