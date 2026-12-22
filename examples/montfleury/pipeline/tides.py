"""Tidal helpers: B-spline trend + harmonic least squares; prep() cleans a series for tidal analysis.
Run from the work directory (run_all.py does this)."""
import pandas as pd, numpy as np
from scipy.interpolate import BSpline
from scipy.signal import lombscargle
S=pd.read_pickle('series.pkl'); et=pd.read_pickle('et.pkl')
E=pd.Series(et['Signal [nstr]'].values,index=pd.to_datetime(et['UTC']))
F={'Q1':0.893244,'O1':0.929536,'S1':1.0,'N2':1.895982,'M2':1.932274,'S2':2.0}
def prep(k):
    s=S[k].copy()
    if k=='P_ttn': s=s*10.197
    else: s=s[s>381.5]
    s=s.resample('30min').mean()
    med=s.rolling('6h',center=True,min_periods=3).median()
    s[(s-med).abs()>0.05]=np.nan
    return s.dropna()
def design(t,t0,t1,freqs,kn=2.0):
    td=(t-t0).total_seconds().values/86400; T=(t1-t0).total_seconds()/86400
    knots=np.arange(0,T+kn,kn); k=3
    tt=np.r_[[knots[0]]*k,knots,[knots[-1]]*k]
    nb=len(tt)-k-1
    B=np.column_stack([BSpline(tt,np.eye(nb)[i],k)(np.clip(td,0,knots[-1])) for i in range(nb)])
    H=[];[H.extend([np.cos(2*np.pi*f*td),np.sin(2*np.pi*f*td)]) for f in freqs]
    return (np.column_stack([B,np.array(H).T]) if H else B),B.shape[1],td
def fit(s,t0,t1,freqs=F):
    s=s[(s.index>=t0)&(s.index<t1)]
    X,nb,td=design(s.index,t0,t1,list(freqs.values()))
    keep=np.abs(X[:,:nb]).sum(1)>0
    c,*_=np.linalg.lstsq(X,s.values,rcond=None)
    res=s.values-X@c
    out={}
    for i,(n,f) in enumerate(freqs.items()):
        a,b=c[nb+2*i],c[nb+2*i+1]
        out[n]=(np.hypot(a,b),np.degrees(np.arctan2(b,a)))  # x=A cos(2pi f t - phi)
    # noise floor: LSQ amplitude at off-tidal freqs on residual (+ trend removed)
    hp=res
    fr=np.r_[np.linspace(0.80,1.10,61),np.linspace(1.80,2.10,61)]
    tid=np.array([0.893244,0.929536,0.997262,1.0,1.002738,1.895982,1.932274,2.0,2.005476,1.86455,0.958])
    fr=fr[np.min(np.abs(fr[:,None]-tid[None,:]),1)>0.015]
    amps=[]
    for f in fr:
        Xf=np.column_stack([np.cos(2*np.pi*f*td),np.sin(2*np.pi*f*td)])
        cc,*_=np.linalg.lstsq(Xf,hp,rcond=None); amps.append(np.hypot(*cc))
    return out,np.median(amps),len(s),res.std(),td,hp
