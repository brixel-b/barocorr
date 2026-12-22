"""Core: barometric response function by regression deconvolution, with a
site-specific lag window, and correction of water levels.

See the package docstring (``help(barocorr)``) for the method."""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import pandas as pd

RHO_W, G = 1000.0, 9.80665
HPA_TO_M = 100.0 / (RHO_W * G)      # 1 hPa = 0.0101972 m of water
BAR_TO_M = 1e5 / (RHO_W * G)        # 1 bar = 10.1972 m of water

# ----------------------------------------------------------------------- helpers
def _windows_mask(index: pd.DatetimeIndex, windows, default: bool) -> np.ndarray:
    if not windows:
        return np.full(len(index), default)
    m = np.zeros(len(index), bool)
    for a, b in windows:
        m |= (index >= pd.Timestamp(a, tz="UTC")) & (index < pd.Timestamp(b, tz="UTC"))
    return m


def _lagmat(x: np.ndarray, K: int) -> np.ndarray:
    n = len(x)
    L = np.full((n, K + 1), np.nan)
    for k in range(K + 1):
        L[k:, k] = x[: n - k]
    return L


def _hac_cov(X: np.ndarray, e: np.ndarray, L: int) -> np.ndarray:
    """Newey–West covariance with Bartlett weights and bandwidth L."""
    XtXi = np.linalg.pinv(X.T @ X)
    Xe = X * e[:, None]
    S = Xe.T @ Xe
    for l in range(1, L + 1):
        w = 1.0 - l / (L + 1.0)
        G_ = Xe[l:].T @ Xe[:-l]
        S += w * (G_ + G_.T)
    return XtXi @ S @ XtXi


def _ols(X, y):
    c, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ c
    return c, e


# ------------------------------------------------------------------------ result
@dataclass
class BRFResult:
    """Fitted barometric response function."""
    a: np.ndarray                 # impulse response per lag step (m/m)
    freq: str                     # regression time step, e.g. '1h'
    K: int                        # number of lags used (window = K * step)
    se_brf: np.ndarray            # HAC standard error of the cumulative BRF
    r2: float                     # R² of the differenced regression
    n: int                        # rows used in the final fit
    const: float                  # constant term (m per step, linear trend)
    t_half_h: float               # hours until BE falls to half its lag-0 value (nan if it does not)
    t_eq_h: float                 # hours after which BE stays within plateau_tol of its long-lag value
    be_long: float                # long-lag BE (mean over the second half of the K_max fit)
    plateau_ok: bool              # did the response flatten before K_max?
    criterion_table: pd.DataFrame = field(default_factory=pd.DataFrame)
    et_coef: np.ndarray | None = None
    et_lags: int = 0
    label: str = ""

    @property
    def step_hours(self) -> float:
        return pd.Timedelta(self.freq).total_seconds() / 3600.0

    @property
    def lags_h(self) -> np.ndarray:
        return np.arange(self.K + 1) * self.step_hours

    @property
    def brf(self) -> np.ndarray:
        return np.cumsum(self.a)

    @property
    def be(self) -> np.ndarray:
        return -self.brf

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame({"lag_h": self.lags_h, "impulse": self.a, "BRF": self.brf,
                             "BE": self.be, "se": self.se_brf})

    def summary(self) -> str:
        be = self.be
        pick = [k for k in (0, 1, 3, 6, 12, 24, 48, 72, 96, 120, 168) if k / self.step_hours <= self.K]
        idx = [int(round(k / self.step_hours)) for k in pick]
        rows = "  ".join(f"{k:>4.0f}h:{be[i]:5.2f}±{self.se_brf[i]:.2f}" for k, i in zip(pick, idx))
        return (f"BRF {self.label}: K = {self.K} steps ({self.K * self.step_hours:.0f} h), n = {self.n}, "
                f"R² = {self.r2:.2f}\n  BE(lag): {rows}\n"
                f"  t_half = {self.t_half_h:.1f} h, t_eq = {self.t_eq_h:.1f} h, long-lag BE = {self.be_long:.2f}"
                f"{'' if self.plateau_ok else '  (WARNING: no plateau before K_max)'}")


# --------------------------------------------------------------------------- fit
def _prepare(h, p, freq, et=None):
    hr = h.resample(freq).mean()
    pr = p.resample(freq).mean()
    idx = hr.index.union(pr.index)
    hr, pr = hr.reindex(idx), pr.reindex(idx)
    out = pd.DataFrame({"h": hr, "p": pr, "dh": hr.diff(), "dp": pr.diff()})
    if et is not None:
        out["det"] = et.resample(freq).mean().reindex(idx).diff()
    return out


def fit_brf(h: pd.Series, p: pd.Series, K="auto", K_max: int | None = None,
            K_candidates: Sequence[int] | None = None, freq="1h",
            calib=None, exclude=None, max_step=None, et: pd.Series | None = None,
            et_lags: int = 0, select="cv", criterion="bic", n_folds=5, cv_highpass="5D", cv_tol=0.02,
            plateau_tol=0.05, plateau_z=2.0,
            hac_bandwidth: int | None = None, label="") -> BRFResult:
    """Fit the barometric response function of one well.

    Parameters
    ----------
    h, p : Series (UTC DatetimeIndex), water level and air pressure, same length unit.
    K : int or 'auto'. Number of lag steps. 'auto' selects it from the data (see module doc).
    K_max : largest window tried with K='auto' (steps). Default 7 days of steps.
    K_candidates : windows tried (steps). Default: 0, 1, 3, 6, 12, 18, 24, 36, 48, 72,
        96, 120, 144, 168 h converted to steps and capped at K_max.
    freq : regression step ('1h' recommended for loggers at ≤ 30 min).
    calib : list of (start, end) windows used for fitting (e.g. exclude pumping tests by
        not covering them). None = whole record.
    exclude : list of (start, end) windows removed from the fit (applied after calib).
    max_step : drop rows where |dh| exceeds this (m per step), e.g. 0.02 to skip spikes,
        sensor handling and pump events.
    et, et_lags : optional Earth-tide series (e.g. areal strain) and its number of lags,
        to fit the Earth-tide response jointly (Toll & Rasmussen 2007). Use when the well
        shows an Earth-tide response (confined systems).
    select : 'cv' (default), 'bic' or 'plateau' — rule used to choose K when K='auto'.
    criterion : 'bic' or 'aic' (reported in the table; used when select='bic').
    n_folds, cv_highpass, cv_tol : blocked cross-validation settings (see module doc).
    plateau_tol, plateau_z : a lag is on the plateau when |BE - BE_long| <= max(plateau_tol,
        plateau_z * se). t_eq is the lag after which all lags are on the plateau.
    hac_bandwidth : Newey–West bandwidth (rows); default = max(K, 4(n/100)^(2/9)).
    """
    step_h = pd.Timedelta(freq).total_seconds() / 3600.0
    if K_max is None:
        K_max = int(round(168 / step_h))
    if K_candidates is None:
        K_candidates = sorted({int(round(x / step_h)) for x in
                               (0, 1, 3, 6, 12, 18, 24, 36, 48, 72, 96, 120, 144, 168)})
    K_candidates = [k for k in K_candidates if k <= K_max]

    D = _prepare(h, p, freq, et)
    idx = D.index
    use = _windows_mask(idx, calib, True) & ~_windows_mask(idx, exclude, False)
    dh = D["dh"].values
    use &= np.isfinite(dh)
    if max_step is not None:
        use &= np.abs(np.nan_to_num(dh, nan=np.inf)) < max_step

    dp = D["dp"].values
    det = D["det"].values if et is not None else None

    def design(Kk, rows):
        cols = [_lagmat(dp, Kk)[rows]]
        if det is not None and et_lags is not None:
            cols.append(_lagmat(det, et_lags)[rows])
        cols.append(np.ones((rows.sum(), 1)))
        return np.hstack(cols)

    def rows_valid(Kk):
        ok = use & np.all(np.isfinite(_lagmat(dp, Kk)), axis=1)
        if det is not None:
            ok &= np.all(np.isfinite(_lagmat(det, et_lags)), axis=1)
        return ok

    # --- 1) choose K on a common sample
    table = []
    rows_max = rows_valid(K_max)
    nmax = int(rows_max.sum())
    if nmax < 10 * (K_max + 2):
        warnings.warn(f"{label}: only {nmax} rows valid for K_max={K_max}; "
                      "lag selection may be unstable (reduce K_max or add data).")
    y = dh[rows_max]
    fits = {}
    for Kk in K_candidates + ([K_max] if K_max not in K_candidates else []):
        X = design(Kk, rows_max)
        c, e = _ols(X, y)
        rss = float(e @ e)
        kpar = X.shape[1]
        crit = nmax * np.log(rss / nmax) + (np.log(nmax) if criterion == "bic" else 2.0) * kpar
        table.append(dict(K=Kk, lag_h=Kk * step_h, n=nmax, rss=rss, k=kpar, crit=crit,
                          r2=1 - rss / float(((y - y.mean()) ** 2).sum())))
        fits[Kk] = c
    table = pd.DataFrame(table).sort_values("K").reset_index(drop=True)
    table["dcrit"] = table["crit"] - table["crit"].min()

    # plateau diagnostic from the K_max fit, using its (HAC) uncertainty: the cumulative
    # BRF is a running sum of noisy coefficients, so its tail wanders; a lag is "on the
    # plateau" when BE stays within max(plateau_tol, z * se) of the long-lag value.
    Xm = design(K_max, rows_max)
    cm, em = _ols(Xm, y)
    Lm = hac_bandwidth or max(K_max, int(np.floor(4 * (nmax / 100.0) ** (2 / 9))))
    covm = _hac_cov(Xm, em, Lm)[: K_max + 1, : K_max + 1]
    Ctm = np.tril(np.ones((K_max + 1, K_max + 1)))
    se_max = np.sqrt(np.clip(np.diag(Ctm @ covm @ Ctm.T), 0, None))
    be_max = -np.cumsum(cm[: K_max + 1])
    tail = slice(int(0.5 * K_max), K_max + 1)
    be_long = float(np.mean(be_max[tail]))
    tol = np.maximum(plateau_tol, plateau_z * se_max)
    outside = np.where(np.abs(be_max - be_long) > tol)[0]
    t_eq_steps = int(outside[-1] + 1) if len(outside) else 0
    plateau_ok = t_eq_steps < int(0.5 * K_max)

    # blocked cross-validation on the *levels*: for each candidate window, fit on all
    # but one contiguous block, correct the held-out block and measure the variance of
    # its high-passed corrected levels (periods < cv_highpass). This scores what the
    # correction is for, out of sample, so it is not biased towards long windows.
    hlev = D["h"].values
    plev = D["p"].interpolate(limit=6).values
    pos = np.where(rows_max)[0]
    edges = np.linspace(0, len(pos), n_folds + 1).astype(int)
    cv = {Kk: [] for Kk in table["K"]}
    for f in range(n_folds):
        test_pos = pos[edges[f]:edges[f + 1]]
        if len(test_pos) < 48:
            continue
        train = rows_max.copy()
        train[test_pos[0]:test_pos[-1] + 1] = False
        blk = slice(test_pos[0], test_pos[-1] + 1)
        for Kk in table["K"]:
            c_, _ = _ols(design(Kk, train), dh[train])
            hb_ = _lagmat(plev - np.nanmean(plev), Kk) @ c_[: Kk + 1]
            hc = pd.Series(hlev - hb_, index=idx)
            hp = hc - hc.rolling(cv_highpass, center=True, min_periods=12).mean()
            v = hp.iloc[blk][use[blk]].dropna()
            cv[Kk].append((float((v ** 2).sum()), len(v)))
    table["cv_rmse"] = [np.sqrt(sum(a for a, _ in cv[k]) / max(1, sum(b for _, b in cv[k])))
                        if cv[k] else np.nan for k in table["K"]]

    if K == "auto":
        K_bic = int(table.loc[table["crit"].idxmin(), "K"])
        best = np.nanmin(table["cv_rmse"])
        K_cv = int(table.loc[table["cv_rmse"] <= best * (1 + cv_tol), "K"].min())
        if select == "cv":
            K_sel = K_cv
        elif select == "bic":
            K_sel = K_bic
        elif select == "plateau":
            K_sel = min(K_max, max(K_bic, t_eq_steps))
        else:
            raise ValueError("select must be 'cv', 'bic' or 'plateau'")
        if not plateau_ok:
            warnings.warn(f"{label}: BE has not reached a plateau within the first half of "
                          f"K_max = {K_max * step_h:.0f} h; increase K_max or check the data.")
        if K_sel < t_eq_steps and select != "plateau":
            warnings.warn(f"{label}: selected window ({K_sel * step_h:.0f} h) is shorter than the "
                          f"plateau time t_eq = {t_eq_steps * step_h:.0f} h; the slow tail "
                          "(|BE| <= tolerance) is left uncorrected.")
    else:
        K_sel = int(K)

    # --- 2) final fit with K_sel on all rows valid for it
    rows = rows_valid(K_sel)
    X = design(K_sel, rows)
    y = dh[rows]
    c, e = _ols(X, y)
    n = int(rows.sum())
    L = hac_bandwidth or max(K_sel, int(np.floor(4 * (n / 100.0) ** (2 / 9))))
    cov = _hac_cov(X, e, L)
    a = c[: K_sel + 1]
    Ct = np.tril(np.ones((K_sel + 1, K_sel + 1)))
    se = np.sqrt(np.clip(np.diag(Ct @ cov[: K_sel + 1, : K_sel + 1] @ Ct.T), 0, None))
    et_coef = c[K_sel + 1: K_sel + 2 + et_lags] if det is not None else None
    be = -np.cumsum(a)
    half = np.where(be <= be[0] / 2.0)[0] if be[0] > 0 else np.array([])
    t_half = float(half[0] * step_h) if len(half) else float("nan")
    r2 = 1 - float(e @ e) / float(((y - y.mean()) ** 2).sum())
    return BRFResult(a=a, freq=freq, K=K_sel, se_brf=se, r2=r2, n=n, const=float(c[-1]),
                     t_half_h=t_half, t_eq_h=t_eq_steps * step_h, be_long=be_long,
                     plateau_ok=plateau_ok, criterion_table=table, et_coef=et_coef,
                     et_lags=et_lags if det is not None else 0, label=label)


# ---------------------------------------------------------------------- correct
def barometric_component(p: pd.Series, res: BRFResult, p_ref: float | None = None) -> pd.Series:
    """h_baro(t) = sum_k a_k [p(t-k) - p_ref] on the regression step grid.

    p_ref defaults to the mean pressure of ``p`` (corrected levels then refer to average
    atmospheric conditions). Gaps in p up to 6 steps are interpolated.
    """
    pr = p.resample(res.freq).mean().interpolate(limit=6)
    if p_ref is None:
        p_ref = float(pr.mean())
    x = (pr - p_ref).values
    hb = _lagmat(x, res.K) @ res.a
    return pd.Series(hb, index=pr.index, name="h_baro")


def correct(h: pd.Series, p: pd.Series, res: BRFResult, p_ref: float | None = None,
            et: pd.Series | None = None, return_component=False):
    """Barometrically corrected water levels at the original time stamps of ``h``.

    The barometric component (step grid) is interpolated linearly in time to the
    times of ``h``. If the BRF was fitted with Earth-tide terms and ``et`` is given,
    the Earth-tide component is removed as well.
    """
    hb = barometric_component(p, res, p_ref)
    if et is not None and res.et_coef is not None:
        er = et.resample(res.freq).mean()
        er = (er - er.mean()).reindex(hb.index).interpolate(limit=6)
        hb = hb + pd.Series(_lagmat(er.values, res.et_lags) @ res.et_coef, index=hb.index)
    hbi = hb.reindex(hb.index.union(h.index)).interpolate("time", limit=2).reindex(h.index)
    out = (h - hbi).rename("h_corr")
    return (out, hbi.rename("h_baro")) if return_component else out


