"""Fig. 5 – theoretical Earth tide and fitted solar/lunar tides, well C.
Run from the work directory (run_all.py does this)."""
from config import figpath
import pandas as pd, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, matplotlib.dates as mdates
from tides import prep, design, F
t0,t1=pd.Timestamp('2026-08-01',tz='UTC'),pd.Timestamp('2026-10-22',tz='UTC')
et=pd.read_pickle('et.pkl'); E=pd.Series(et['Signal [nstr]'].values,index=pd.to_datetime(et['UTC']))
E=E[(E.index>=t0)&(E.index<t1)]
s=prep('C_a3c4'); s=s[(s.index>=t0)&(s.index<t1)]
fr=list(F.values()); names=list(F)
X,nb,td=design(s.index,t0,t1,fr); c,*_=np.linalg.lstsq(X,s.values,rcond=None)
g=pd.date_range(t0,t1,freq='10min',inclusive='left'); Xg,_,_=design(g,t0,t1,fr)
comp={}
for i,n in enumerate(names):
    comp[n]=pd.Series(Xg[:,nb+2*i:nb+2*i+2]@c[nb+2*i:nb+2*i+2]*1000,g)
    print(n,'amp mm %.2f'%(np.hypot(*c[nb+2*i:nb+2*i+2])*1000))
solar=comp['S1']+comp['S2']; lunar=comp['Q1']+comp['O1']+comp['N2']+comp['M2']
hp=pd.Series((s.values-X[:,:nb]@c[:nb])*1000,s.index)
fig,ax=plt.subplots(4,1,figsize=(11,9.4),gridspec_kw=dict(height_ratios=[1,1,1,1.15]))
ax[0].plot(E.index,E.values,lw=.5,color='#6c3483')
ax[0].set_ylabel('Areal strain (nstr)')
ax[0].set_title('(a) Theoretical Earth tide at Meyrin (areal strain, ETERNA/pygtide): spring–neap cycles',loc='left',fontsize=10)
ax[1].plot(solar.index,solar.values,lw=.5,color='#d35400')
ax[1].set_ylabel('Head (mm)')
ax[1].set_title('(b) Solar (atmospheric-pressure) tides fitted to well C: S1 + S2, amplitude ≈ 6 + 5 mm',loc='left',fontsize=10)
ax[2].plot(lunar.index,lunar.values,lw=.5,color='#1f4e79')
ax[2].set_ylabel('Head (mm)')
ax[2].set_title('(c) Lunar (Earth-tide) harmonics fitted to well C: Q1 + O1 + N2 + M2 (at noise level)',loc='left',fontsize=10)
for a in ax[1:3]: a.set_ylim(-14,14)
for a in ax[:3]:
    a.set_xlim(t0,t1); a.xaxis.set_major_locator(mdates.MonthLocator()); a.xaxis.set_minor_locator(mdates.WeekdayLocator(byweekday=0))
    a.xaxis.set_major_formatter(mdates.DateFormatter('%d %b %Y'))
z0,z1=pd.Timestamp('2026-09-01',tz='UTC'),pd.Timestamp('2026-09-11',tz='UTC')
w=lambda x:x[(x.index>=z0)&(x.index<z1)]
ax[3].plot(w(hp).index,w(hp).values,'.',ms=2.2,color='0.55',label='Well C, detrended (30-min means)')
ax[3].plot(w(solar+lunar).index,w(solar+lunar).values,lw=1.4,color='#d35400',label='Simulated tides (sum of fitted harmonics)')
ax2=ax[3].twinx(); ax2.plot(w(E).index,w(E).values,lw=1,color='#6c3483',ls='--',label='Earth-tide strain (right axis)')
ax2.set_ylabel('Strain (nstr)',color='#6c3483'); ax2.tick_params(axis='y',colors='#6c3483'); ax2.spines[['top']].set_visible(False)
ax[3].set_ylabel('Head (mm)'); ax[3].set_xlim(z0,z1)
ax[3].xaxis.set_major_locator(mdates.DayLocator()); ax[3].xaxis.set_major_formatter(mdates.DateFormatter('%d %b'))
ax[3].set_title('(d) Zoom 1–11 Sep 2026: data vs simulated tides; the head follows the solar day, not the lunar strain',loc='left',fontsize=10)
h1,l1=ax[3].get_legend_handles_labels(); h2,l2=ax2.get_legend_handles_labels()
ax[3].legend(h1+h2,l1+l2,frameon=False,fontsize=8.3,ncol=3,loc='upper left',bbox_to_anchor=(0,-0.16))
v=w(hp).values; ax[3].set_ylim(v.min()-3,v.max()+3); ax[3].set_xlabel('')
for a in ax: a.grid(alpha=.25,lw=.4); a.spines[['top','right']].set_visible(False)
ax2.spines[['right']].set_visible(True)
plt.tight_layout(); plt.savefig(figpath('wellC_simulated_tides_Aug-Oct2026.png'),dpi=200)
