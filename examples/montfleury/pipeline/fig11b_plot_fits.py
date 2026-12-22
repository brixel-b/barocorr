"""Fig. 11 (step b) – plot of model fits.
Run from the work directory (run_all.py does this)."""
from config import figpath
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import warnings; warnings.filterwarnings('ignore')
from fitpt import model_s, GEOM, TSTOP, logbin
R=pd.read_pickle('final_fits.pkl'); PR=pd.read_pickle('profile2.pkl')
def bourdet(t,s,L=0.3):
    lt=np.log(t); d=np.full_like(s,np.nan)
    for i in range(len(t)):
        l=np.where(lt<=lt[i]-L)[0]; r=np.where(lt>=lt[i]+L)[0]
        if len(l)==0 or len(r)==0: continue
        a,b=l[-1],r[0]; d1=(s[i]-s[a])/(lt[i]-lt[a]); d2=(s[b]-s[i])/(lt[b]-lt[i])
        d[i]=(d1*(lt[b]-lt[i])+d2*(lt[i]-lt[a]))/(lt[b]-lt[a])
    return d
sty={'theis':('#7f8c8d','--','Theis'),'neuman':('#2e86c1','-','Neuman-type (TTim)'),'neuman_bnd':('#d35400','-','Neuman-type + no-flow boundary')}
fig=plt.figure(figsize=(12,11)); gs=fig.add_gridspec(3,2,height_ratios=[1,1,0.8],width_ratios=[1,1.2])
for r,w in enumerate(GEOM):
    g=GEOM[w]; d=R[(w,'neuman')]['d']
    a=fig.add_subplot(gs[r,0]); b=fig.add_subplot(gs[r,1])
    tp,sp=d['tp'],d['sp']; dv=bourdet(tp,sp)
    a.loglog(tp*24,sp,'o',ms=3.2,mfc='none',mew=.8,color='k',label='Corrected data: drawdown')
    m=dv>0; a.loglog(tp[m]*24,dv[m],'s',ms=3,color='k',mfc='0.6',mew=.4,label='Corrected data: derivative')
    td=np.logspace(np.log10(tp.min()),np.log10(TSTOP*0.999),120)
    for kind,(c,ls,nm) in sty.items():
        sm=model_s(R[(w,kind)]['p'],kind,g,td)
        a.loglog(td*24,sm,ls=ls,color=c,lw=1.3,label=nm)
        dm=bourdet(td,sm); mm=dm>0; a.loglog(td[mm]*24,dm[mm],ls=':',color=c,lw=1.2)
    a.set_xlim(0.1,1000); a.set_ylim(1e-3,0.6)
    a.set_xlabel('Time since pumping start (h)'); a.set_ylabel('s and ds/dln t (m)')
    a.set_title(f'({"ac"[r]}) {g["name"]}, r = {g["r"]:.0f} m: pumping phase (fitted)',loc='left',fontsize=9.5)
    if r==0: a.legend(frameon=False,fontsize=7.6,loc='upper left')
    # time series incl. recovery (not fitted)
    tr,sr=d['traw'],d['sraw']
    b.plot(tr,sr*100,'.',ms=1.2,color='0.55',label='Corrected data (10 min)')
    tt=np.linspace(0.01,40,600)
    for kind,(c,ls,nm) in sty.items():
        b.plot(tt,model_s(R[(w,kind)]['p'],kind,g,tt)*100,ls=ls,color=c,lw=1.3,label=nm)
    b.axvline(TSTOP,color='k',lw=.6,ls='--'); b.text(TSTOP+0.3,0.97,'pump off →\nrecovery not fitted',transform=b.get_xaxis_transform(),fontsize=7.8,va='top')
    b.invert_yaxis(); b.set_xlim(0,40); b.set_xlabel('Days since pumping start'); b.set_ylabel('Drawdown (cm)')
    b.set_title(f'({"bd"[r]}) {g["name"]}: pumping and recovery',loc='left',fontsize=9.5)
h,l=b.get_legend_handles_labels()
c=fig.add_subplot(gs[2,:])
for w,mk in zip(GEOM,['o','s']):
    for kind,ls in [('neuman','--'),('neuman_bnd','-')]:
        q=PR[(PR.well==w)&(PR.kind==kind)]
        c.semilogx(q.kz,q.rmse,ls=ls,marker=mk,ms=4,color='#1f4e79' if w=='A_9c5f' else '#5d6d7e',label=f'{w[0]}: {"with" if kind=="neuman_bnd" else "no"} boundary')
c.axvspan(1e-5,1e-4,color='#f5cba7',alpha=.5,lw=0); c.text(3.2e-5,c.get_ylim()[1]*0.95 if False else 0.5,'HGE\nconclusion',ha='center',fontsize=8,color='#a04000',transform=c.get_xaxis_transform())
c.axvline(5.4e-4,color='#a04000',lw=.8,ls=':'); c.text(5.4e-4,0.92,' HGE Neuman fit (VB)',fontsize=7.8,color='#a04000',transform=c.get_xaxis_transform())
c.set_xlabel('Kz/Kr fixed (–)'); c.set_ylabel('RMSE of best fit (mm)'); c.set_ylim(0,None)
c.set_title('(e) Fit quality vs. fixed anisotropy (all other parameters re-fitted)',loc='left',fontsize=9.5)
c.legend(frameon=False,fontsize=8,ncol=4,loc='upper right')
for ax in fig.axes: ax.grid(alpha=.25,lw=.4,which='both'); ax.spines[['top','right']].set_visible(False)
fig.suptitle('Vieux-Bureau test, barometrically corrected data: model fits (Q = 72 m³/h, pumping phase only)',x=0.01,ha='left',fontsize=10.5)
fig.legend(h,l,frameon=False,fontsize=8.3,ncol=4,loc='upper left',bbox_to_anchor=(0.06,0.975),markerscale=6)
plt.tight_layout(rect=(0,0,1,0.955)); plt.savefig(figpath('pumptest_model_fits.png'),dpi=200)
