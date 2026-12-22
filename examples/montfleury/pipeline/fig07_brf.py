"""Fig. 7 – barometric response functions.
Run from the work directory (run_all.py does this)."""
from config import figpath
import pandas as pd, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, matplotlib.dates as mdates
D=pd.read_pickle('brf.pkl'); res,P,K=D['res'],D['P'],D['K']
# ---- Figure 1: BRFs
fig,ax=plt.subplots(figsize=(6.4,4.2))
lab={'A_9c5f':'A','B_654a':'B','C_a3c4':'C (pumped well)','P_ttn':'P'}
col={'A_9c5f':'#1f4e79','B_654a':'#2e86c1','C_a3c4':'#d35400','P_ttn':'#5d6d7e'}
for k in ['A_9c5f','B_654a','C_a3c4','P_ttn']:
    ax.plot(np.arange(K+1),-res[k]['B'],'-o',ms=2.2,lw=1.2,color=col[k],label=f"{lab[k]}  (R² of hourly changes = {res[k]['r2']:.2f})")
ax.axhline(0,color='0.6',lw=.6); ax.set_xlim(0,K); ax.set_ylim(-0.1,1.05)
ax.set_xlabel('Time lag (h)'); ax.set_ylabel('Barometric efficiency, −BRF (–)')
ax.set_title('Barometric response functions (regression deconvolution,\nCointrin QFE, hourly, fitted outside the pumping test)',loc='left',fontsize=9.5)
ax.legend(frameon=False,fontsize=8); ax.grid(alpha=.25,lw=.4); ax.spines[['top','right']].set_visible(False)
ax.set_xticks(range(0,K+1,12))
plt.tight_layout(); plt.savefig(figpath('barometric_response_functions.png'),dpi=220)
