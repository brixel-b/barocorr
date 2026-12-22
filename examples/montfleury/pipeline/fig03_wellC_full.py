"""Fig. 3 – well C full raw record.
Run from the work directory (run_all.py does this)."""
from config import figpath
import pandas as pd, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, matplotlib.dates as mdates
S=pd.read_pickle('series.pkl'); s=S['C_a3c4']
# break lines at gaps > 3 h
g=s.index.to_series().diff()>pd.Timedelta('3h')
gaps=[(s.index[i-1],s.index[i]) for i in np.where(g.values)[0]]
big=[(a,b) for a,b in gaps if b-a>pd.Timedelta('2D')]
print('gaps >2 d:',[(a.date(),b.date(),(b-a).days) for a,b in big])
x=s.copy(); ins=pd.Series(np.nan,index=[a+pd.Timedelta('1s') for a,b in gaps]); x=pd.concat([x,ins]).sort_index()
print('min',s.min(),s.idxmin())
fig,ax=plt.subplots(2,1,figsize=(11,6.6),sharex=True,gridspec_kw=dict(height_ratios=[1,1.6]))
pt=(pd.Timestamp('2026-01-28 09:00',tz='UTC'),pd.Timestamp('2026-02-27 10:20',tz='UTC'))
for a in ax:
    a.axvspan(*pt,color='#f5cba7',alpha=.45,lw=0)
    for b0,b1 in big: a.axvspan(b0,b1,color='0.9',lw=0)
    a.plot(x.index,x.values,lw=.45,color='#d35400')
    a.grid(alpha=.25,lw=.4); a.spines[['top','right']].set_visible(False); a.set_ylabel('Head (m a.s.l.)')
ax[0].set_title('(a) Full range',loc='left',fontsize=10)
ax[0].text(pt[0]+(pt[1]-pt[0])/2,ax[0].get_ylim()[0]+0.3,'Vieux-Bureau\npumping test',ha='center',va='bottom',fontsize=8.5,color='#a04000')
ax[1].set_ylim(381.95,382.9)
ax[1].set_title('(b) Zoom on natural head range (pumping-test period clipped; grey = data gaps > 2 days)',loc='left',fontsize=10)
ax[1].xaxis.set_major_locator(mdates.MonthLocator()); ax[1].xaxis.set_major_formatter(mdates.DateFormatter('%b\n%Y'))
ax[1].set_xlim(s.index[0],s.index[-1])
fig.suptitle('Well C (logger …019d73): raw head record, 1 Nov 2025 – 22 Oct 2026',x=0.01,ha='left',fontsize=10.5)
plt.tight_layout(); plt.savefig(figpath('wellC_full_timeseries.png'),dpi=200)
