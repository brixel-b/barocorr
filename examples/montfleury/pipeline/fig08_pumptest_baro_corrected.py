"""Fig. 8 – pumping test, raw vs barometrically corrected, with derivatives.
Run from the work directory (run_all.py does this)."""
from config import figpath
import pandas as pd, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, matplotlib.dates as mdates
import warnings; warnings.filterwarnings('ignore')
D=pd.read_pickle('corrected.pkl')
tp0=pd.Timestamp('2026-01-28 09:00',tz='UTC'); tp1=pd.Timestamp('2026-02-27 10:20',tz='UTC')
lab={'C_a3c4':'C – pumped well (likely Vieux-Bureau)','A_9c5f':'A – observation well','P_ttn':'P – observation well (raw pressure)'}
def bourdet(t,s,L=0.3):
    lt=np.log(t); d=np.full_like(s,np.nan)
    for i in range(len(t)):
        l=np.where(lt<=lt[i]-L)[0]; r=np.where(lt>=lt[i]+L)[0]
        if len(l)==0 or len(r)==0: continue
        a,b=l[-1],r[0]; d1=(s[i]-s[a])/(lt[i]-lt[a]); d2=(s[b]-s[i])/(lt[b]-lt[i])
        d[i]=(d1*(lt[b]-lt[i])+d2*(lt[i]-lt[a]))/(lt[b]-lt[a])
    return d
def logbin(t,s,n=12):
    e=10**np.arange(-1.3,np.log10(t.max())+0.01,1/n); idx=np.digitize(t,e); u=np.unique(idx)
    return np.array([np.exp(np.mean(np.log(t[idx==i]))) for i in u]),np.array([np.median(s[idx==i]) for i in u])
fig,ax=plt.subplots(3,2,figsize=(12,10),gridspec_kw=dict(width_ratios=[1.35,1]))
for r,k in enumerate(['C_a3c4','A_9c5f','P_ttn']):
    d=D[k]; a=ax[r,0]; b=ax[r,1]
    for key,col,nm,lw in [('raw','0.65','Raw',.6),('corr','#1a5276','Barometric correction',.8)]:
        ser=d[key]; pre=ser[tp0-pd.Timedelta('6h' if k=='C_a3c4' else '12h'):tp0]; h0=pre.median()
        a.plot(ser.index,(h0-ser)*100,lw=lw,color=col,label=nm)
        x=ser[(ser.index>tp0)&(ser.index<tp1)]
        t=(x.index-tp0).total_seconds().values/3600; s=h0-x.values
        t,s=logbin(t,s); m=s>1e-3
        b.loglog(t[m],s[m],'o',ms=2.6,mfc='none',mew=.7,color=col,label=f'{nm}: drawdown')
        dv=bourdet(t,s); mm=dv>0
        b.loglog(t[mm],dv[mm],lw=1.3 if key=='corr' else 1.0,ls='-' if key=='corr' else ':',color=col,label=f'{nm}: derivative')
    for v in (tp0,tp1): a.axvline(v,color='k',lw=.6,ls='--')
    a.invert_yaxis(); a.set_ylabel('Drawdown (cm)'); a.set_title(f'({"ace"[r]}) {lab[k]}',loc='left',fontsize=10)
    a.set_xlim(pd.Timestamp('2026-01-24',tz='UTC'),pd.Timestamp('2026-03-12',tz='UTC'))
    if k=='C_a3c4':
        a.set_ylim(125,-5); a.set_xlim(pd.Timestamp('2026-01-27 20:00',tz='UTC'),pd.Timestamp('2026-03-01',tz='UTC'))
        a.text(0.95,0.62,'record after 1 Mar not shown\n(sensor datum changes)',transform=a.transAxes,ha='right',va='top',fontsize=7.5,color='0.4')
        a.legend(frameon=False,fontsize=8.5,loc='lower left')
    a.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=0)); a.xaxis.set_major_formatter(mdates.DateFormatter('%d %b'))
    b.set_xlabel('Time since pumping start (h)'); b.set_ylabel('s, ds/dln t (m)')
    b.set_title(f'({"bdf"[r]}) Diagnostic plot, pumping phase (log-binned, Bourdet L = 0.3)',loc='left',fontsize=10)
    b.set_xlim(0.05,800); b.set_ylim(1e-3,8)
    if r==0: b.legend(frameon=False,fontsize=7.8,loc='upper left',ncol=2)
for a in ax.flat: a.grid(alpha=.25,lw=.4,which='both'); a.spines[['top','right']].set_visible(False)
fig.suptitle('Vieux-Bureau pumping test, Jan–Mar 2026: barometric correction with Cointrin pressure (lagged response function, 0–72 h)',x=0.01,ha='left',fontsize=10.5)
plt.tight_layout(); plt.savefig(figpath('pumptest_baro_corrected.png'),dpi=200)
