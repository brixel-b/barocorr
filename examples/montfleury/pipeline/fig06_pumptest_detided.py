"""Fig. 6 – pumping test, S1+S2 tide removal only.
Run from the work directory (run_all.py does this)."""
from config import figpath
import pandas as pd, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, matplotlib.dates as mdates
D=pd.read_pickle('detided.pkl')
tp0=pd.Timestamp('2026-01-28 09:00',tz='UTC'); tp1=pd.Timestamp('2026-02-27 10:20',tz='UTC')
lab={'C_a3c4':'C – pumped well (likely Vieux-Bureau)','A_9c5f':'A – observation well','P_ttn':'P – observation well (raw pressure)'}
def bourdet(t,s,L=0.2):
    lt=np.log(t); d=np.full_like(s,np.nan)
    for i in range(len(t)):
        l=np.where(lt<=lt[i]-L)[0]; r=np.where(lt>=lt[i]+L)[0]
        if len(l)==0 or len(r)==0: continue
        a,b=l[-1],r[0]
        d1=(s[i]-s[a])/(lt[i]-lt[a]); d2=(s[b]-s[i])/(lt[b]-lt[i])
        d[i]=(d1*(lt[b]-lt[i])+d2*(lt[i]-lt[a]))/(lt[b]-lt[a])
    return d
fig,ax=plt.subplots(3,2,figsize=(12,10),gridspec_kw=dict(width_ratios=[1.35,1]))
for r,k in enumerate(['C_a3c4','A_9c5f','P_ttn']):
    d=D[k]; raw=d['raw']; cl=d['clean']
    # static level: median of 12 h before pumping (C: 6 h, after step test)
    pre=raw[tp0-pd.Timedelta('6h' if k=='C_a3c4' else '12h'):tp0]
    h0r=pre.median(); h0c=cl[pre.index[0]:tp0].median()
    a=ax[r,0]
    a.plot(raw.index,(h0r-raw)*100,lw=.6,color='0.65',label='Raw')
    a.plot(cl.index,(h0c-cl)*100,lw=.8,color='#d35400',label='Tides (S1+S2) removed')
    a.axvline(tp0,color='k',lw=.6,ls='--'); a.axvline(tp1,color='k',lw=.6,ls='--')
    a.invert_yaxis(); a.set_ylabel('Drawdown (cm)')
    a.set_title(f'({"ace"[r]}) {lab[k]}',loc='left',fontsize=10)
    a.set_xlim(pd.Timestamp('2026-01-24',tz='UTC'),pd.Timestamp('2026-03-12',tz='UTC'))
    a.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=0)); a.xaxis.set_major_formatter(mdates.DateFormatter('%d %b'))
    if r==0: a.legend(frameon=False,fontsize=8.5,loc='lower left')
    if k=='C_a3c4': a.set_ylim(125,-5); a.set_xlim(pd.Timestamp('2026-01-27 20:00',tz='UTC'),pd.Timestamp('2026-03-01 00:00',tz='UTC')); a.text(0.95,0.62,'record after 1 Mar not shown\n(sensor datum changes)',transform=a.transAxes,ha='right',va='top',fontsize=7.5,color='0.4')
    # log-log pumping phase
    b=ax[r,1]
    for ser,h0,col,nm in [(raw,h0r,'0.6','Raw'),(cl,h0c,'#d35400','Tides removed')]:
        x=ser[(ser.index>tp0)&(ser.index<tp1)]
        t=(x.index-tp0).total_seconds().values/3600; s=(h0-x.values)
        # log-spaced bins (12 per decade), median in each bin
        e=10**np.arange(-1.3,np.log10(t.max())+0.01,1/12); idx=np.digitize(t,e)
        tb=np.array([np.exp(np.mean(np.log(t[idx==i]))) for i in np.unique(idx) if (idx==i).sum()>0])
        sb=np.array([np.median(s[idx==i]) for i in np.unique(idx) if (idx==i).sum()>0])
        t,s=tb,sb; m=(t>0.05)&(s>1e-3)
        b.loglog(t[m],s[m],'o',ms=2.6,mfc='none',mew=.7,color=col,alpha=.8,label=f'{nm}: drawdown')
        dv=bourdet(t,s,0.3); mm=(dv>0)
        b.loglog(t[mm],dv[mm],lw=1.3 if col!='0.6' else 1.0,color=col,ls='-' if col!='0.6' else ':',label=f'{nm}: derivative')
    b.set_xlabel('Time since pumping start (h)'); b.set_ylabel('s, ds/dln t (m)')
    b.set_title(f'({"bdf"[r]}) Diagnostic plot, pumping phase (log-binned, Bourdet L = 0.3)',loc='left',fontsize=10)
    b.set_xlim(0.05,800); b.set_ylim(1e-3,8)
    if r==0: b.legend(frameon=False,fontsize=7.8,loc='upper left',ncol=2)
for a in ax.flat: a.grid(alpha=.25,lw=.4,which='both'); a.spines[['top','right']].set_visible(False)
fig.suptitle('Vieux-Bureau pumping test, Jan–Mar 2026: removing the solar tides (S1+S2, fitted outside the test)',x=0.01,ha='left',fontsize=10.5)
plt.tight_layout(); plt.savefig(figpath('pumptest_detided.png'),dpi=200)
for k in D:
    w=D[k]; m=(w['raw'].index>tp0+pd.Timedelta('2D'))&(w['raw'].index<tp1)
    hp=lambda x:(x-x.rolling('2D',center=True).mean())[m].std()*1000
    print(k,'subdaily-to-2d std mm raw %.1f clean %.1f'%(hp(w['raw']),hp(w['clean'])))
