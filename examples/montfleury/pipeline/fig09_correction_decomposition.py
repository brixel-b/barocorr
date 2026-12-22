"""Fig. 9 – decomposition of the correction: weather vs atmospheric tides.
Run from the work directory (run_all.py does this)."""
from config import figpath
import pandas as pd, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, matplotlib.dates as mdates
import warnings; warnings.filterwarnings('ignore')
from tides import design
B=pd.read_pickle('brf.pkl'); res,P,K=B['res'],B['P'],B['K']
C=pd.read_pickle('corrected.pkl'); T=pd.read_pickle('detided.pkl')
tp0=pd.Timestamp('2026-01-28 09:00',tz='UTC'); tp1=pd.Timestamp('2026-02-27 10:20',tz='UTC')
w0,w1=pd.Timestamp('2026-01-24',tz='UTC'),pd.Timestamp('2026-03-12',tz='UTC')
# atmospheric tide in pressure: S1+S2 fitted on 2026 Cointrin record
Pf=P.interpolate(limit=6).dropna(); t0,t1=Pf.index[0],Pf.index[-1]+pd.Timedelta('1h')
X,nb,_=design(Pf.index,t0,t1,[1.0,2.0],kn=3); c,*_=np.linalg.lstsq(X,Pf.values,rcond=None)
ptide=pd.Series(X[:,nb:]@c[nb:],Pf.index).reindex(P.index)
print('pressure S1,S2 amp (mm water):',[round(np.hypot(*c[nb+2*i:nb+2*i+2])*1000,2) for i in range(2)])
lab={'A_9c5f':'A – observation well','P_ttn':'P – observation well','C_a3c4':'C – pumped well'}
fig,ax=plt.subplots(4,1,figsize=(11,10.5),gridspec_kw=dict(height_ratios=[1,1,1,0.9]))
stats={}
for r,k in enumerate(['A_9c5f','P_ttn','C_a3c4']):
    b=res[k]['b']
    hb_tot=sum(b[j]*P.shift(j) for j in range(K+1))
    hb_tid=sum(b[j]*ptide.shift(j) for j in range(K+1))
    hb_syn=hb_tot-hb_tid
    sl=lambda x:x[w0:w1]
    tot=sl(hb_tot); tot=tot-tot[tp0-pd.Timedelta('12h'):tp0].mean()
    tid=sl(hb_tid); syn=sl(hb_syn); syn=syn-syn[tp0-pd.Timedelta('12h'):tp0].mean()
    emp=T[k]['tide'][w0:w1]
    a=ax[r]
    a.plot(tot.index,tot*100,lw=1.3,color='#1a5276',label='Total barometric correction (BRF ⊗ Cointrin pressure)')
    a.plot(syn.index,syn*100,lw=.9,color='#7fb3d5',label='  of which non-tidal (weather systems)')
    a.plot(tid.index,tid*100,lw=.8,color='#d35400',label='  of which atmospheric tides (BRF ⊗ S1+S2 pressure)')
    a.plot(emp.index,emp*100,lw=.7,color='#27ae60',ls='--',label='Empirical tide correction (S1+S2 fitted to the well)')
    for v in (tp0,tp1): a.axvline(v,color='k',lw=.6,ls='--')
    a.axhline(0,color='0.7',lw=.5); a.set_ylabel('Head correction (cm)')
    a.set_title(f'({"abc"[r]}) {lab[k]}',loc='left',fontsize=10); a.set_xlim(w0,w1)
    a.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=0)); a.xaxis.set_major_formatter(mdates.DateFormatter('%d %b'))
    lo,hi=np.nanmin(tot*100),np.nanmax(tot*100); a.set_ylim(lo-1.5,hi+2.5)
    m=(lambda x:x[tp0:tp1])
    stats[k]=dict(total=m(tot).std()*1000,nontidal=m(syn).std()*1000,tides=m(tid).std()*1000,empirical=m(emp).std()*1000)
# bar summary
st=pd.DataFrame(stats).T; print(st.round(1))
a=ax[3]; x=np.arange(3); wdt=0.2
cols=['#1a5276','#7fb3d5','#d35400','#27ae60']; names=['Total barometric','Non-tidal (weather)','Atmospheric tides (via BRF)','Empirical tides']
for i,(cn,cl,nm) in enumerate(zip(['total','nontidal','tides','empirical'],cols,names)):
    v=st.loc[['A_9c5f','P_ttn','C_a3c4'],cn].values
    bb=a.bar(x+(i-1.5)*wdt,v,wdt,color=cl,label=nm)
    for xi,vi in zip(x+(i-1.5)*wdt,v): a.text(xi,vi+0.8,f'{vi:.1f}',ha='center',va='bottom',fontsize=7.5)
a.set_xticks(x); a.set_xticklabels(['A','P','C']); a.set_ylabel('Std during test (mm)')
a.set_ylim(0,st.values.max()*1.5)
a.set_title('(d) Size of each correction during the pumping test (standard deviation)',loc='left',fontsize=10)
a.legend(frameon=False,fontsize=8,ncol=4,loc='upper center')
for a in ax: a.grid(alpha=.25,lw=.4); a.spines[['top','right']].set_visible(False)
fig.suptitle('Decomposition of the barometric correction, Vieux-Bureau test (Jan–Mar 2026)',x=0.01,ha='left',fontsize=10.5)
h,l=ax[0].get_legend_handles_labels(); fig.legend(h,l,frameon=False,fontsize=8.3,ncol=2,loc='upper left',bbox_to_anchor=(0.06,0.975))
plt.tight_layout(rect=(0,0,1,0.95)); plt.savefig(figpath('correction_decomposition.png'),dpi=200)
