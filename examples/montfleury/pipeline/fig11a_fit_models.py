"""Fig. 11 (step a) – model fits (Theis, Neuman-type, + boundary) and Kz/Kr profile; slow (~5 min).
Run from the work directory (run_all.py does this)."""
import numpy as np, pandas as pd
import fitpt
from fitpt import *
for k in ['neuman','neuman_bnd']:
    nm,x0,lo,hi=fitpt.SPEC[k]; lo=list(lo); hi=list(hi); lo[2]=-6; hi[2]=-3; x0=list(x0); x0[2]=-4.5
    fitpt.SPEC[k]=(nm,x0,lo,hi)
R={}
for w in GEOM:
    for kind in ['theis','neuman','neuman_bnd']:
        R[(w,kind)]=fitpt.fit(w,kind)
        p=R[(w,kind)]['p']; print(w,kind,np.round(p,3),'rmse',round(R[(w,kind)]['rmse']*1000,2),'aic',round(R[(w,kind)]['aic'],1),'rec',round(R[(w,kind)]['rec_rmse']*1000,2),flush=True)
    R[(w,'neuman_raw')]=fitpt.fit(w,'neuman','raw'); print(w,'raw',np.round(R[(w,'neuman_raw')]['p'],3),flush=True)
pd.to_pickle(R,'final_fits.pkl')
# profile over Kz/Kr with constrained Ss (neuman_bnd and neuman)
from scipy.optimize import least_squares
prof=[]
for w in GEOM:
    g=GEOM[w]; d=data(w,'corr')
    for kind in ['neuman','neuman_bnd']:
        names,x0,lo,hi=fitpt.SPEC[kind]
        for lkz in [-5,-4,-3.5,-3,-2.5,-2,-1,0]:
            free=[i for i in range(len(x0)) if i!=3]
            def full(q,lkz=lkz): p=np.array(x0,float); p[free]=q; p[3]=lkz; return p
            f=lambda q: model_s(full(q),kind,g,d['tp'])-d['sp']
            best=None
            for lsy in (-1.5,-0.8):
                q0=np.array(x0,float); q0[1]=lsy; q0=q0[free]
                r=least_squares(f,q0,bounds=(np.array(lo)[free],np.array(hi)[free]),x_scale='jac',max_nfev=200,diff_step=1e-3)
                if best is None or r.cost<best.cost: best=r
            p=full(best.x); prof.append(dict(well=w,kind=kind,kz=10**lkz,rmse=np.sqrt(np.mean(f(best.x)**2))*1000,T=10**p[0]*g['b']/86400,Sy=10**p[1],Ss=10**p[2],trend=p[4]*1000,rimg=10**p[5] if kind=='neuman_bnd' else np.nan))
            print(prof[-1],flush=True)
pd.DataFrame(prof).to_pickle('profile2.pkl')
