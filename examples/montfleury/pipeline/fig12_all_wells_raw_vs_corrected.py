"""Fig. 12 – all wells, raw vs corrected, 2026.
Run from the work directory (run_all.py does this)."""
from config import figpath
import pandas as pd, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, matplotlib.dates as mdates
B=pd.read_pickle('brf.pkl'); res,P,K=B['res'],B['P'],B['K']; S=pd.read_pickle('series.pkl')
Pf=P.interpolate(limit=6)
t0,t1=pd.Timestamp('2026-01-01',tz='UTC'),pd.Timestamp('2026-11-01',tz='UTC')
tp0=pd.Timestamp('2026-01-28 09:00',tz='UTC'); tp1=pd.Timestamp('2026-02-27 10:20',tz='UTC')
lab={'A_9c5f':'A (logger …019f5d, head)','B_654a':'B (logger …74f836, head)','C_a3c4':'C (logger …019d73, pumped well, head)','P_ttn':'P (logger …019d72, raw pressure → m of water)'}
def brk(s,gap='6h'):
    g=s.index.to_series().diff()>pd.Timedelta(gap)
    return pd.concat([s,pd.Series(np.nan,index=s.index[g.values]-pd.Timedelta('1s'))]).sort_index()
fig,ax=plt.subplots(4,1,figsize=(11,11.5),sharex=True)
stats={}
for a,k in zip(ax,['A_9c5f','B_654a','C_a3c4','P_ttn']):
    s=S[k].copy()
    if k=='P_ttn': s=s*10.197
    else: s=s[(s>380.5)&(s<383.5)]
    s=s[t0:t1]
    med=s.rolling('6h',center=True,min_periods=3).median(); s=s[(s-med).abs()<0.05]
    s=s.resample('30min').mean().dropna()
    hb=sum(res[k]['b'][j]*Pf.shift(j) for j in range(K+1))
    hb=hb.reindex(hb.index.union(s.index)).interpolate('time',limit=2).reindex(s.index)
    hb=hb-hb.mean()
    c=(s-hb).dropna()
    a.plot(*(lambda x:(x.index,x.values))(brk(s)),lw=.5,color='0.62',label='Raw')
    a.plot(*(lambda x:(x.index,x.values))(brk(c)),lw=.6,color='#1a5276',label='Barometrically corrected')
    a.axvspan(tp0,tp1,color='#f5cba7',alpha=.4,lw=0)
    a.set_ylabel('Head (m a.s.l.)' if k!='P_ttn' else 'Water column (m)')
    hp=lambda x:(x-x.rolling('5D',center=True,min_periods=20).mean())['2026-03-12':'2026-10-20'].std()*1000
    stats[k]=(hp(s),hp(c))
    if k=='C_a3c4':
        a.set_ylim(380.75,383.05)
        a.text(0.62,0.5,'Steps on 27 Jan and 1–2 Mar: sensor handling / datum changes\nAfter the June gap: datum ~0.4 m too high (suspected)',transform=a.transAxes,ha='left',va='center',fontsize=7.8,color='0.35')
    a.set_title(f'({"abcd"[list(lab).index(k)]}) {lab[k]}   —   fluctuations < 5 days (Mar–Oct std): raw {stats[k][0]:.1f} mm → corrected {stats[k][1]:.1f} mm',loc='left',fontsize=9.5)
ax[0].legend(frameon=False,fontsize=8.5,loc='lower right',ncol=2)
ax[0].text(tp0+(tp1-tp0)/2,0.96,'pumping test',transform=ax[0].get_xaxis_transform(),ha='center',va='top',fontsize=8,color='#a04000')
ax[-1].set_xlim(t0,t1); ax[-1].xaxis.set_major_locator(mdates.MonthLocator()); ax[-1].xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
for a in ax: a.grid(alpha=.25,lw=.4); a.spines[['top','right']].set_visible(False)
fig.suptitle('Montfleury wells, 2026: raw vs barometrically corrected (lagged response 0–72 h, Genève-Cointrin pressure; 30-min means)',x=0.01,ha='left',fontsize=10.5)
plt.tight_layout(); plt.savefig(figpath('all_wells_raw_vs_corrected.png'),dpi=200)
print({k:tuple(round(v,1) for v in x) for k,x in stats.items()})
