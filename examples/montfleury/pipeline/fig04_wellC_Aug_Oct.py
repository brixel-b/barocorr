"""Fig. 4 – well C, Aug–Oct 2026.
Run from the work directory (run_all.py does this)."""
from config import figpath
import pandas as pd, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, matplotlib.dates as mdates
S=pd.read_pickle('series.pkl'); s=S['C_a3c4']['2026-08-01':'2026-10-31']
g=s.index.to_series().diff()>pd.Timedelta('3h')
gaps=[(s.index[i-1],s.index[i]) for i in np.where(g.values)[0]]
x=pd.concat([s,pd.Series(np.nan,index=[a+pd.Timedelta('1s') for a,b in gaps])]).sort_index()
d=s.resample('1D').mean()
fig,ax=plt.subplots(figsize=(11,4.3))
ax.plot(x.index,x.values,lw=.5,color='#d35400',label='Raw head (10-min)')
ax.plot(d.index+pd.Timedelta('12h'),d.values,lw=1.4,color='k',label='Daily mean')
ax.set_ylabel('Head (m a.s.l.)'); ax.set_xlim(pd.Timestamp('2026-08-01',tz='UTC'),s.index[-1])
ax.xaxis.set_major_locator(mdates.MonthLocator()); ax.xaxis.set_minor_locator(mdates.WeekdayLocator(byweekday=0))
ax.xaxis.set_major_formatter(mdates.DateFormatter('%d %b %Y'))
ax.grid(alpha=.25,lw=.4,which='both'); ax.spines[['top','right']].set_visible(False)
ax.legend(frameon=False,fontsize=8.5,loc='upper right')
ax.set_title('Well C (logger …019d73), 1 Aug – 22 Oct 2026 (record ends 22 Oct). Datum probably ~0.4 m too high after the June reinstallation.',loc='left',fontsize=9.5)
plt.tight_layout(); plt.savefig(figpath('wellC_Aug-Oct2026.png'),dpi=200)
print(len(gaps),[(a,b) for a,b in gaps][:10])
