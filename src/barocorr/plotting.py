"""Plotting helpers."""
from __future__ import annotations

import numpy as np

# ------------------------------------------------------------------------- plot
def plot_brf(results: dict, ax=None, colors=None, show_se=True, show_teq=True):
    """Plot BE(lag) = -BRF for one or several wells: ``results = {'A': res_A, ...}``."""
    import matplotlib.pyplot as plt
    if ax is None:
        _, ax = plt.subplots(figsize=(6.4, 4.2))
    for i, (name, r) in enumerate(results.items()):
        c = (colors or {}).get(name, f"C{i}")
        ax.plot(r.lags_h, r.be, "-o", ms=2.2, lw=1.2, color=c,
                label=f"{name}  (K = {r.K * r.step_hours:.0f} h, R² = {r.r2:.2f})")
        if show_se:
            ax.fill_between(r.lags_h, r.be - 2 * r.se_brf, r.be + 2 * r.se_brf, color=c, alpha=.15, lw=0)
        if show_teq and np.isfinite(r.t_eq_h):
            ax.axvline(r.t_eq_h, color=c, lw=.6, ls=":")
    ax.axhline(0, color="0.6", lw=.6)
    ax.set_xlabel("Time lag (h)")
    ax.set_ylabel("Barometric efficiency, −BRF (–)")
    ax.grid(alpha=.25, lw=.4)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8)
    return ax




def set_style():
    """Consistent, publication-style matplotlib defaults used in the tutorials."""
    import matplotlib as mpl
    mpl.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 200, "font.size": 9.5, "axes.titlesize": 10,
        "axes.titlelocation": "left", "axes.labelsize": 9.5, "legend.fontsize": 8.5,
        "legend.frameon": False, "axes.grid": True, "grid.alpha": .25, "grid.linewidth": .4,
        "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.0,
        "figure.constrained_layout.use": True,
    })


#: colours used in the tutorials
COLORS = {"A": "#1f4e79", "B": "#2e86c1", "C": "#d35400", "P": "#5d6d7e",
          "raw": "0.6", "corr": "#1a5276", "pressure": "#6c3483", "model": "#d35400"}
