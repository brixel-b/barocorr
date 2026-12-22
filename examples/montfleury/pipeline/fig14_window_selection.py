"""Fig. 14 – site-specific barometric lag window: blocked cross-validation score vs window
length, and the data-driven BRFs (±2 HAC standard errors) with their plateau times.
Run from the work directory (run_all.py does this)."""
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import barocorr as bc
from config import figpath, WELLS
R = pd.read_pickle('brf_results.pkl')
col = {'A_9c5f': '#1f4e79', 'B_654a': '#2e86c1', 'C_a3c4': '#d35400', 'P_ttn': '#5d6d7e'}
fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
for k, v in R.items():
    r = v['auto']; t = r.criterion_table
    rel = t['cv_rmse'] / t['cv_rmse'].min()
    ax[0].plot(t['lag_h'], rel, '-o', ms=3, color=col[k], label=f"{WELLS[k]['label']}: selected {r.K * r.step_hours:.0f} h")
    sel = t.loc[t['K'] == r.K]
    ax[0].plot(sel['lag_h'], sel['cv_rmse'] / t['cv_rmse'].min(), 'o', ms=9, mfc='none', mew=1.4, color=col[k])
ax[0].axhline(1.02, color='0.5', lw=.7, ls='--')
ax[0].set_xlabel('Lag window K (h)'); ax[0].set_ylabel('Out-of-sample RMS of corrected levels\n(relative to best window)')
ymax = max((v['auto'].criterion_table['cv_rmse'] / v['auto'].criterion_table['cv_rmse'].min()).max() for v in R.values())
ax[0].set_yscale('log'); ax[0].set_ylim(0.93, ymax * 1.08); ax[0].set_xlim(-3, 172)
from matplotlib.ticker import FixedLocator, NullLocator
ax[0].yaxis.set_major_locator(FixedLocator([1, 1.1, 1.25, 1.5, 2, 3, 4, 5])); ax[0].yaxis.set_minor_locator(NullLocator())
ax[0].yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter('%g'))
ax[0].set_title('(a) Blocked cross-validation (5 folds, periods < 5 d)', loc='left', fontsize=10)
ax[0].legend(frameon=False, fontsize=8.5, title='Selected = shortest window within 2 % of best (dashed line)', title_fontsize=8.5)
bc.plot_brf({WELLS[k]['label']: v['auto'] for k, v in R.items()}, ax=ax[1],
            colors={WELLS[k]['label']: col[k] for k in R})
ax[1].set_xlim(0, 100); ax[1].set_ylim(-0.15, 1.05)
leg = ax[1].legend(frameon=True, fontsize=8, loc='upper right'); leg.get_frame().set_facecolor('white'); leg.get_frame().set_edgecolor('none'); leg.get_frame().set_alpha(1); leg.set_zorder(10)
ax[1].set_title('(b) Data-driven BRFs (±2 HAC s.e.; dotted = plateau time t_eq)', loc='left', fontsize=10)
for a in ax: a.grid(alpha=.25, lw=.4); a.spines[['top', 'right']].set_visible(False)
fig.suptitle('Site-specific barometric lag window, chosen from the local data', x=0.01, ha='left', fontsize=10.5)
plt.tight_layout(); plt.savefig(figpath('barometric_window_selection.png'), dpi=200)
for k, v in R.items():
    print(v['auto'].summary())
