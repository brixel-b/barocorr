"""Fig. 1 – least-squares amplitude spectra, diurnal and semidiurnal bands.
Run from the work directory (run_all.py does this)."""
from config import figpath
import pandas as pd, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from tides import *
t0,t1=pd.Timestamp('2026-03-20',tz='UTC'),pd.Timestamp('2026-10-20',tz='UTC')
names={'A_9c5f':'A (…19f5d, level)','B_654a':'B (…f836, level)','C_a3c4':'C (…19d73, level)','P_ttn':'P (…19d72, raw pressure)'}
cols=['#1f4e79','#2e86c1','#d35400','#7f8c8d']
fig,ax=plt.subplots(1,2,figsize=(11,4.6),sharey=True)
fr1=np.arange(0.85,1.08,0.0005); fr2=np.arange(1.85,2.06,0.0005)
band={}
for (k,lab),c in zip(names.items(),cols):
    s=prep(k); s=s[(s.index>=t0)&(s.index<t1)]
    X,nb,td=design(s.index,t0,t1,[])
    cc,*_=np.linalg.lstsq(X,s.values,rcond=None); r=s.values-X@cc
    for a,fr in zip(ax,[fr1,fr2]):
        A=[]
        for f in fr:
            Xf=np.column_stack([np.cos(2*np.pi*f*td),np.sin(2*np.pi*f*td)])
            q,*_=np.linalg.lstsq(Xf,r,rcond=None); A.append(np.hypot(*q)*1000)
        a.semilogy(fr,A,color=c,lw=0.9,label=lab)
    # synoptic band (2-10 d) std
    h=s.resample('1h').mean().interpolate(limit=12)
    sy=(h.rolling('48h',center=True).mean()-h.rolling('240h',center=True).mean())
    band[k]=sy.std()*1000
lines={'Q1':0.893244,'O1':0.929536,'P1':0.997262,'S1':1.0,'K1':1.002738,'N2':1.895982,'M2':1.932274,'S2':2.0,'K2':2.005476}
for a in ax:
    for n,f in lines.items():
        if a.get_xlim()[0]<=f<=a.get_xlim()[1]:
            a.axvline(f,color='0.6',lw=0.6,ls='--',zorder=0)
            dx={'P1':-0.004,'K1':0.004,'S2':-0.003,'K2':0.004}.get(n,0); y={'S1':13,'S2':13}.get(n,9 if n in('P1','K1','K2') else 13)
            a.text(f+dx,y,n,ha='center',va='bottom',fontsize=8,color='0.3')
    a.set_xlabel('Frequency (cycles per day)'); a.grid(alpha=.25,which='both',lw=.4)
    a.spines[['top','right']].set_visible(False)
ax[0].set_ylim(0.02,20); ax[0].set_ylabel('Amplitude (mm)')
ax[0].set_title('Diurnal band',fontsize=10,loc='left'); ax[1].set_title('Semidiurnal band',fontsize=10,loc='left')
fig.legend(*ax[0].get_legend_handles_labels(),fontsize=8.5,frameon=False,loc='lower center',ncol=4,bbox_to_anchor=(0.5,0.0))
fig.suptitle('Montfleury piezometers, 20 Mar – 20 Oct 2026: least-squares amplitude spectra (trend removed)',fontsize=10.5,x=0.01,ha='left')
plt.tight_layout(rect=(0,0.07,1,1)); plt.savefig(figpath('montfleury_tidal_spectra.png'),dpi=200)
print('synoptic (2-10 d) std mm:',{k:round(v,1) for k,v in band.items()})
