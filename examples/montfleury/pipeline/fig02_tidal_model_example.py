"""Fig. 2 – trend + tidal-harmonic model, example window (Aug 2026).
Run from the work directory (run_all.py does this)."""
from config import figpath
import pandas as pd, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, matplotlib.dates as mdates
from tides import prep, design, F
t0,t1=pd.Timestamp('2026-03-20',tz='UTC'),pd.Timestamp('2026-10-20',tz='UTC')
z0,z1=pd.Timestamp('2026-08-01',tz='UTC'),pd.Timestamp('2026-08-22',tz='UTC')
fr=list(F.values()); R={}
for k in ['C_a3c4','P_ttn','B_654a']:
    s=prep(k); s=s[(s.index>=t0)&(s.index<t1)]
    X,nb,td=design(s.index,t0,t1,fr)
    c,*_=np.linalg.lstsq(X,s.values,rcond=None)
    trend=X[:,:nb]@c[:nb]; tide=X[:,nb:]@c[nb:]
    # dense model on regular grid for display
    g=pd.date_range(z0,z1,freq='10min')
    Xg,_,_=design(g,t0,t1,fr)
    R[k]=dict(s=s,trend=pd.Series(trend,s.index),tide=pd.Series(tide,s.index),
              mg=pd.Series(Xg@c,g),tg=pd.Series(Xg[:,nb:]@c[nb:],g),res=pd.Series(s.values-trend-tide,s.index))
    hp=s.values-trend
    print(k,'tidal var explained of detrended: %.0f%%'%(100*(1-np.var(hp-tide)/np.var(hp))),'res std mm %.1f'%(1000*np.std(hp-tide)))
lab={'C_a3c4':'C (…19d73)','P_ttn':'P (…19d72, raw pressure → m)','B_654a':'B (…f836)'}
col={'C_a3c4':'#d35400','P_ttn':'#5d6d7e','B_654a':'#2e86c1'}
fig,ax=plt.subplots(3,1,figsize=(11,8.2),sharex=True,gridspec_kw=dict(height_ratios=[1.2,1.2,0.8]))
w=lambda x:x[(x.index>=z0)&(x.index<z1)]
# (a) raw + full model, C
k='C_a3c4'; d=R[k]
ax[0].plot(w(d['s']).index,w(d['s']).values,'.',ms=2.2,color=col[k],label='Measured (30-min means)')
ax[0].plot(d['mg'].index,d['mg'].values,'-',lw=1.1,color='k',label='Model: smooth trend + tides (Q1, O1, S1, N2, M2, S2)')
ax[0].set_ylabel('Head (m a.s.l.)'); ax[0].legend(frameon=False,fontsize=8.5,loc='upper right')
ax[0].set_title('(a) Well C: measured head and fitted model',loc='left',fontsize=10)
# (b) detrended + tidal model, C and P
for k in ['C_a3c4','B_654a','P_ttn']:
    d=R[k]; hp=w(d['s']-d['trend'])*1000
    ax[1].plot(hp.index,hp.values,'.',ms=2,color=col[k],alpha=.55)
    ax[1].plot(d['tg'].index,d['tg'].values*1000,'-',lw=1.2,color=col[k],label=lab[k]+': tidal model')
ax[1].axhline(0,color='0.7',lw=.5); ax[1].set_ylabel('Detrended head (mm)')
ax[1].legend(frameon=False,fontsize=8.5,ncol=3,loc='upper left',bbox_to_anchor=(0,1.02))
ax[1].set_ylim(-36,34)
ax[1].set_title('(b) Detrended data (dots) and tidal model (lines)',loc='left',fontsize=10)
# (c) residual
for k in ['C_a3c4','P_ttn']:
    r=w(R[k]['res'])*1000; ax[2].plot(r.index,r.values,lw=.7,color=col[k],label=lab[k])
ax[2].axhline(0,color='0.7',lw=.5); ax[2].set_ylabel('Residual (mm)')
ax[2].legend(frameon=False,fontsize=8.5,ncol=2,loc='upper left')
ax[2].set_title('(c) Residual = data − trend − tides (mostly non-tidal barometric and other forcing)',loc='left',fontsize=10)
ax[2].xaxis.set_major_locator(mdates.DayLocator(interval=2)); ax[2].xaxis.set_major_formatter(mdates.DateFormatter('%d %b'))
ax[2].set_xlabel('2026 (UTC)')
for a in ax: a.grid(alpha=.25,lw=.4); a.spines[['top','right']].set_visible(False)
ax[2].set_xlim(z0,z1)
plt.tight_layout(); plt.savefig(figpath('montfleury_tidal_model_example.png'),dpi=200)
