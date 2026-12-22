"""Pumping-test model fitting helpers (TTim: Theis, Neuman-type multilayer, image-well boundary).
Run from the work directory (run_all.py does this)."""
import ttim, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from scipy.optimize import least_squares
D=pd.read_pickle('corrected.pkl')
tp0=pd.Timestamp('2026-01-28 09:00',tz='UTC'); tp1=pd.Timestamp('2026-02-27 10:20',tz='UTC')
TSTOP=(tp1-tp0).total_seconds()/86400; Q=72*24.0
GEOM={'A_9c5f':dict(r=139.29,b=4.64,name='A (assumed Emma Kammacher)'),'P_ttn':dict(r=224.5,b=5.27,name='P (assumed OM Pharma PZ)')}
def logbin(t,s,n=12):
    e=10**np.arange(np.log10(t.min()),np.log10(t.max())+1e-9,1/n); idx=np.digitize(t,e); u=np.unique(idx)
    return np.array([np.exp(np.mean(np.log(t[idx==i]))) for i in u]),np.array([np.median(s[idx==i]) for i in u])
def data(k,key='corr'):
    ser=D[k][key]; h0=ser[tp0-pd.Timedelta('12h'):tp0].median()
    x=ser[(ser.index>tp0)&(ser.index<pd.Timestamp('2026-03-10',tz='UTC'))]
    t=(x.index-tp0).total_seconds().values/86400; s=h0-x.values
    pm=(t>0.15/24)&(t<TSTOP); rm=t>TSTOP+0.15/24
    tp,sp=logbin(t[pm],s[pm]); trc,src=logbin(t[rm]-TSTOP,s[rm])
    return dict(tp=tp,sp=sp,trec=trc+TSTOP,srec=src,traw=t,sraw=s)
NL=6
def model_s(p,kind,g,t):
    lk,lsy,lss,lkz,c=p[:5]
    b=g['b']; z=np.linspace(0,-b,NL+1)
    if kind=='theis':
        ml=ttim.ModelMaq(kaq=10**lk,z=[0,-b],Saq=10**lss,tmin=1e-4,tmax=60)
        lay=[0]
    else:
        ml=ttim.Model3D(kaq=10**lk,z=z,Saq=[10**lsy]+[10**lss]*(NL-1),kzoverkh=10**lkz,phreatictop=True,tmin=1e-4,tmax=60)
        lay=list(range(NL))
    ttim.Well(ml,0,0,rw=0.104,tsandQ=[(0,Q),(TSTOP,0)],layers=lay)
    if kind=='neuman_bnd':
        ttim.Well(ml,g['r'],10**p[5],rw=0.104,tsandQ=[(0,Q),(TSTOP,0)],layers=lay)
    ml.solve(silent=True)
    h=ml.head(g['r'],0,t)
    s=-np.mean(h,axis=0) if h.ndim==2 else -h
    return s+c*t
SPEC={'theis':(['log10 K (m/d)','-','log10 S/b (1/m)','-','trend (m/d)'],[2.7,0,-2.5,0,0],[1,-.1,-7,-.1,-0.01],[4,.1,-.5,.1,0.01]),
      'neuman':(['log10 K','log10 Sy','log10 Ss','log10 Kz/Kr','trend'],[2.7,-1,-4,-2,0],[1,-2.5,-7,-6,-0.01],[4,-0.3,-2,0,0.01]),
      'neuman_bnd':(['log10 K','log10 Sy','log10 Ss','log10 Kz/Kr','trend','log10 r_image'],[2.7,-1,-4,-2,0,2.6],[1,-2.5,-7,-6,-0.01,1.7],[4,-0.3,-2,0,0.01,4])}
def fit(k,kind,key='corr'):
    g=GEOM[k]; d=data(k,key); names,x0,lo,hi=SPEC[kind]
    fixed=[1,3] if kind=='theis' else []
    free=[i for i in range(len(x0)) if i not in fixed]
    def full(q): p=np.array(x0,float); p[free]=q; return p
    f=lambda q: model_s(full(q),kind,g,d['tp'])-d['sp']
    best=None
    starts=[np.array(x0)[free]]
    if kind!='theis':
        for lkz in (-4,-2,-0.5):
            for lsy in (-1.5,-0.8):
                s0=np.array(x0,float); s0[3]=lkz; s0[1]=lsy; starts.append(s0[free])
    for q0 in starts:
        r=least_squares(f,q0,bounds=(np.array(lo)[free],np.array(hi)[free]),x_scale='jac',max_nfev=400,diff_step=1e-3)
        if best is None or r.cost<best.cost: best=r
    p=full(best.x); res=f(best.x); n=len(res); kpar=len(free)
    rmse=np.sqrt(np.mean(res**2)); aic=n*np.log(np.mean(res**2))+2*kpar
    # approx std errors
    J=best.jac; 
    try: cov=np.linalg.inv(J.T@J)*np.sum(res**2)/(n-kpar); se=np.full(len(x0),np.nan); se[free]=np.sqrt(np.diag(cov))
    except: se=np.full(len(x0),np.nan)
    rec=model_s(p,kind,g,d['trec'])-d['srec']
    return dict(p=p,se=se,rmse=rmse,aic=aic,n=n,rec_rmse=np.sqrt(np.mean(rec**2)),d=d,kind=kind,k=k,key=key)
if __name__=='__main__':
    R={}
    for k in GEOM:
        for kind in ['theis','neuman','neuman_bnd']:
            r=fit(k,kind); R[(k,kind,'corr')]=r
            p=r['p']; b=GEOM[k]['b']
            T=10**p[0]*b/86400
            txt=f"T={T:.2e} m2/s"
            if kind=='theis': txt+=f" S={10**p[2]*b:.2e}"
            else: txt+=f" Sy={10**p[1]:.3f} S={10**p[2]*b:.1e} Kz/Kr={10**p[3]:.1e}"
            if kind=='neuman_bnd': txt+=f" r_img={10**p[5]:.0f} m"
            print(f"{k:7s} {kind:11s} {txt} trend={p[4]*1000:.2f} mm/d | RMSE {r['rmse']*1000:.1f} mm AIC {r['aic']:.1f} | recovery RMSE {r['rec_rmse']*1000:.1f} mm")
        r=fit(k,'neuman','raw'); R[(k,'neuman','raw')]=r; p=r['p']
        print(f"{k:7s} neuman RAW  T={10**p[0]*GEOM[k]['b']/86400:.2e} Sy={10**p[1]:.3f} Kz/Kr={10**p[3]:.1e} RMSE {r['rmse']*1000:.1f} recovery RMSE {r['rec_rmse']*1000:.1f}")
    pd.to_pickle(R,'fits.pkl')
