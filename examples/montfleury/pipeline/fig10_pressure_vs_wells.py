"""Fig. 10 – Cointrin pressure vs wells A and P.
Run from the work directory (run_all.py does this)."""
from config import figpath
import pandas as pd, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, matplotlib.dates as mdates
S=pd.read_pickle('series.pkl'); p=pd.read_pickle('baro.pkl')
t0,t1=pd.Timestamp('2026-01-01',tz='UTC'),pd.Timestamp('2026-11-01',tz='UTC')
def brk(s,gap='3h'):
    g=s.index.to_series().diff()>pd.Timedelta(gap)
    return pd.concat([s,pd.Series(np.nan,index=s.index[g.values]-pd.Timedelta('1s'))]).sort_index()
A=S['A_9c5f']; A=A[(A>381.5)][t0:t1]; P=(S['P_ttn']*10.197)[t0:t1]; pr=p[t0:t1]
tp0=pd.Timestamp('2026-01-28 09:00',tz='UTC'); tp1=pd.Timestamp('2026-02-27 10:20',tz='UTC')
fig,ax=plt.subplots(4,1,figsize=(11,10),gridspec_kw=dict(height_ratios=[1,1,1,1.25]))
ax[0].plot(pr.index,pr.values,lw=.4,color='#6c3483'); ax[0].set_ylabel('QFE (hPa)')
ax[0].set_title('(a) Atmospheric pressure at Genève-Cointrin (station level, 10 min)',loc='left',fontsize=10)
ax[1].plot(*(lambda s:(s.index,s.values))(brk(A,'8h')),lw=.4,color='#1f4e79'); ax[1].set_ylabel('Head (m a.s.l.)')
ax[1].set_title('(b) Well A: head (compensated level)',loc='left',fontsize=10)
ax[2].plot(*(lambda s:(s.index,s.values))(brk(P,'8h')),lw=.4,color='#5d6d7e'); ax[2].set_ylabel('Water column (m)')
ax[2].set_title('(c) Well P: raw sensor pressure converted to m of water (0.1 mbar = 1 mm)',loc='left',fontsize=10)
for a in ax[:3]:
    a.axvspan(tp0,tp1,color='#f5cba7',alpha=.4,lw=0); a.set_xlim(t0,t1)
    a.xaxis.set_major_locator(mdates.MonthLocator()); a.xaxis.set_major_formatter(mdates.DateFormatter('%b'))
ax[0].text(tp0+(tp1-tp0)/2,ax[0].get_ylim()[0]+1,'pumping test',ha='center',va='bottom',fontsize=8,color='#a04000')
# (d) anomalies: Apr 2026, high-pass (remove 5-day running mean), pressure in mm water inverted
z0,z1=pd.Timestamp('2026-01-02',tz='UTC'),pd.Timestamp('2026-01-27',tz='UTC')
hp=lambda s:(s-s.rolling('5D',center=True,min_periods=50).mean())
ph=hp(p.resample('30min').mean())*10.197; Ah=hp(A.resample('30min').mean().interpolate(limit=6))*1000; Ph=hp(P.resample('30min').mean())*1000
w=lambda s:s[z0:z1]
ax[3].plot(w(-ph).index,w(-ph).values,lw=1.1,color='#6c3483',label='− Cointrin pressure (mm of water)')
ax[3].plot(w(Ah).index,w(Ah).values,lw=1.0,color='#1f4e79',label='Well A head')
ax[3].plot(w(Ph).index,w(Ph).values,lw=1.0,color='#5d6d7e',label='Well P water column')
ax[3].axhline(0,color='0.7',lw=.5); ax[3].set_ylabel('Anomaly (mm)'); ax[3].set_xlim(z0,z1)
ax[3].xaxis.set_major_locator(mdates.DayLocator(interval=3)); ax[3].xaxis.set_major_formatter(mdates.DateFormatter('%d %b'))
ax[3].set_title('(d) 2–27 Jan 2026 (before the test), fluctuations < 5 days: inverted air pressure vs water levels',loc='left',fontsize=10)
ax[3].legend(frameon=False,fontsize=8.5,ncol=3,loc='upper left',bbox_to_anchor=(0,1.0))
lo=min(w(-ph).min(),w(Ah).min()); hi=max(w(-ph).max(),w(Ah).max()); ax[3].set_ylim(lo-10,hi+35)
for a in ax: a.grid(alpha=.25,lw=.4); a.spines[['top','right']].set_visible(False)
fig.suptitle('Atmospheric pressure (Cointrin) and groundwater pressure in wells A and P, 2026',x=0.01,ha='left',fontsize=10.5)
plt.tight_layout(); plt.savefig(figpath('cointrin_vs_wells_A_P.png'),dpi=200)
c=pd.concat([-ph,Ah,Ph],axis=1).dropna(); print(c.corr().round(2))
