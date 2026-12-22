"""Fig. 13 – what the delayed barometric response means (step response + real event).
Run from the work directory (run_all.py does this)."""
from config import figpath
import pandas as pd, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, matplotlib.dates as mdates
D=pd.read_pickle('brf.pkl'); res,P,K=D['res'],D['P'],D['K']; S=pd.read_pickle('series.pkl')
a=res['A_9c5f']['b']; BE=-np.cumsum(a)
fig,ax=plt.subplots(3,1,figsize=(10,11.5),gridspec_kw=dict(height_ratios=[0.9,1,1.6]))
# (a) step in air pressure
t=np.arange(-12,97)
step=np.where(t>=0,10*10.197,0)  # +10 hPa -> mm water
ax[0].plot(t,step,color='#6c3483',lw=1.6,drawstyle='steps-post')
ax[0].set_ylabel('Air pressure change\n(mm of water)'); ax[0].set_ylim(-10,120)
ax[0].text(2,90,'+10 hPa at t = 0 (a passing front), then stays high',fontsize=8.5,color='#6c3483',va='top')
ax[0].set_title('(a) Hypothetical forcing: a sudden, lasting rise in air pressure',loc='left',fontsize=10)
# (b) well responses
resp=np.where(t>=0,-np.interp(t,np.arange(K+1),BE,right=BE[-1])*102,0)
resp=np.r_[resp[t<0],resp[t>=0]]
ax[1].plot(t,np.where(t>=0,-0.91*102,0),color='#7f8c8d',ls='--',lw=1.3,drawstyle='steps-post',label='Instant, constant response (BE = 0.91, confined-type)')
ax[1].plot(np.r_[t[t<0],0,t[t>=0]],np.r_[resp[t<0],0,resp[t>=0]],color='#1f4e79',lw=2,label='Delayed response measured in well A (BRF)')
ax[1].plot(t,np.zeros_like(t),color='#27ae60',ls=':',lw=1.5,label='No response (unconfined, air reaches water table at once)')
for k,lab,off in [(0,'0 h: −93 mm (the well feels\nthe full step at once)',(4,-112)),(9,'9 h: half the initial drop',(13,-58)),(24,'24 h: −15 mm',(27,-38)),(48,'48 h: ≈ 0 (water table\nhas caught up)',(46,-26))]:
    y=-BE[k]*102; ax[1].plot(k,y,'o',color='#1f4e79',ms=5,zorder=5)
    ax[1].annotate(lab,(k,y),xytext=off,fontsize=8,color='#1f4e79',va='center',arrowprops=dict(arrowstyle='-',color='#1f4e79',lw=.6))
ax[1].set_ylabel('Well water level change (mm)'); ax[1].set_ylim(-125,15)
ax[1].legend(frameon=False,fontsize=8.2,loc='center right',bbox_to_anchor=(1,0.42))
ax[1].set_title('(b) What the well does: an instant drop that fades over ~2 days',loc='left',fontsize=10)
for x in ax[:2]: x.set_xlim(-12,96); x.set_xticks(range(-12,97,12)); x.set_xlabel('Hours after the pressure step'); x.axvline(0,color='0.5',lw=.6)
# (c) real event, well A, Jan 2026
z0,z1=pd.Timestamp('2026-01-05',tz='UTC'),pd.Timestamp('2026-01-17',tz='UTC')
h=S['A_9c5f']; h=h[(h>381.5)].resample('1h').mean()[z0:z1]
p=P.interpolate(limit=6)
hb=sum(a[j]*p.shift(j) for j in range(K+1))[z0:z1]; hc=-0.91*p[z0:z1]
tt=(h.index-z0).total_seconds()/86400
def fitlin(model):
    m=pd.concat([h,model],axis=1).dropna(); X=np.column_stack([np.ones(len(m)),(m.index-z0).total_seconds()/86400,m.iloc[:,1]])
    X[:,2]=m.iloc[:,1]; c,*_=np.linalg.lstsq(np.column_stack([X[:,0],X[:,1]]),m.iloc[:,0]-m.iloc[:,1],rcond=None)
    return model+c[0]+c[1]*(model.index-z0).total_seconds()/86400
mb=fitlin(hb); mc=fitlin(hc)
x=ax[2]; x2=x.twinx()
x2.plot(p[z0:z1].index,p[z0:z1].values/0.010197,color='#6c3483',lw=1,alpha=.6)
x2.invert_yaxis(); x2.set_ylabel('Cointrin pressure (hPa, inverted axis)',color='#6c3483'); x2.tick_params(axis='y',colors='#6c3483')
x.plot(h.index,h.values,'.',ms=3,color='k',label='Well A, measured')
x.plot(mc.index,mc.values,color='#7f8c8d',ls='--',lw=1.2,label='Instant constant response (BE = 0.91): overshoots slow changes')
x.plot(mb.index,mb.values,color='#1f4e79',lw=1.6,label='Delayed response (BRF): follows the data')
hcorr=(h-hb.reindex(h.index)); hcorr=hcorr-hcorr.mean()+h.mean()
hcc=(h-hc.reindex(h.index)); hcc=hcc-hcc.mean()+h.mean()
x.plot(hcc.index,hcc.values,color='#b9770e',ls=(0,(4,1.5,1,1.5)),lw=1.1,label='Corrected with the constant factor (residual swings remain, inverted)')
x.plot(hcorr.index,hcorr.values,color='#d35400',lw=2.0,label='Corrected with the delayed response: h − (BRF convolved with p)')
x.set_ylabel('Head (m a.s.l.)'); x.set_xlim(z0,z1)
print('corrected std (BRF) %.1f mm, (constant) %.1f mm, raw %.1f mm'%(hcorr.std()*1000,hcc.std()*1000,h.std()*1000))
x.xaxis.set_major_locator(mdates.DayLocator(interval=1)); x.xaxis.set_major_formatter(mdates.DateFormatter('%d %b'))
x.set_title('(c) Real example, well A, 5–17 Jan 2026 (before the test): models and corrected heads',loc='left',fontsize=10)
x.set_ylim(min(h.min(),mc.min(),hcc.min())-0.01,max(h.max(),mc.max(),hcc.max())+0.01)
x.legend(frameon=False,fontsize=8,loc='upper left',ncol=2,bbox_to_anchor=(0,-0.07))
for q in [*ax,x2]: q.grid(alpha=.25,lw=.4); q.spines[['top']].set_visible(False)
for q in ax[:2]: q.spines[['right']].set_visible(False)
x.spines[['right']].set_visible(False)
r=lambda m:np.sqrt(np.nanmean((h-m.reindex(h.index))**2))*1000
print('rmse BRF %.1f mm, constant %.1f mm'%(r(mb),r(mc)))
fig.suptitle('What "delayed response" means: water level in an open well after an air-pressure change',x=0.01,ha='left',fontsize=10.5)
plt.tight_layout(); plt.savefig(figpath('delayed_barometric_response.png'),dpi=200)
