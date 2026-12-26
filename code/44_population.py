"""The attack on every loan of the sample, with frozen habits (theta_*). Usage: 44_population.py YEAR threads [LIMIT]
Certified loans: exact recovery on all of them, lender-clustered intervals, calibration. All loans: how many amounts are known with >= 90% certainty.
Writes aggregates only."""
import sys,json,time; from lib2 import *
Y=int(sys.argv[1]); nt=int(sys.argv[2]); LIM=int(sys.argv[3]) if len(sys.argv)>3 else None; nb.set_num_threads(nt); t0=time.time(); rng=np.random.default_rng(Y+44); X=sample(Y); X=X.select([c for c in ('lei','L','V','r','d','pts','s','cat') if c in X.columns]); out=dict(year=Y)
for c in (0,1):
    x=X.filter(pl.col('cat')==c); 
    if LIM: x=x.head(LIM)
    th=theta(Y,c); ok,T,tol=certified(x); n=len(x); L,V,r,d=arrays(x); D=np.nan_to_num(x['pts'].to_numpy()); s=x['s'].to_numpy(); H=np.zeros(n); p=np.zeros(n); g=np.zeros(n); u=time.time()
    for a in range(0,n,200000):
        z=slice(a,a+200000); O=post(L[z],V[z],r[z],d[z],th); H[z]=np.nan_to_num(O[:,0]); p[z]=np.nan_to_num(O[:,1]); g[z]=p[z]; w=np.flatnonzero(D[z]>0)+a
        if len(w): g[w]=np.nan_to_num(go(L[w],V[w],r[w],half(d[w]),th,D=D[w],s=s[w])[:,1])
    e=np.abs(H[ok]-T)<=tol; q=p[ok]; t=q>=.9; code=np.unique(x['lei'].gather(ok).cast(pl.Categorical).to_physical().to_numpy(),return_inverse=True)[1]; G=code.max()+1; B=rng.integers(0,G,(2000,G)); f=lambda v: np.bincount(code,weights=v,minlength=G)[B].sum(1); N=f(np.ones(len(ok))); m=np.bincount(code,minlength=G); lm=(np.bincount(code,weights=e,minlength=G)/m)[m>=30]; pay=D>0
    out[CAT[c]]=dict(n=n,sec=time.time()-u,ge90_ratio=int((p>=.9).sum()),mean_post_top=float(p[p>=.9].mean()),payers=int(pay.sum()),payers_ge90=int((g[pay]>=.9).sum()),payers_ge90_ratio=int((p[pay]>=.9).sum()),ge90_fee=int((g>=.9).sum()),
      cert=dict(n=len(ok),lenders=int(G),exact=float(e.mean()),ci=np.percentile(f(e)/N,[2.5,97.5]).tolist(),ge90=float(t.mean()),n90=int(t.sum()),acc90=float(e[t].mean()),lender_mean=float(lm.mean()),calib=[[lo,int(k.sum()),float(q[k].mean()),float(e[k].mean())] for lo,hi in ((0,.1),(.1,.3),(.3,.5),(.5,.7),(.7,.9),(.9,.97),(.97,1.01)) for k in [(q>=lo)&(q<hi)] if k.sum()>=50]))
    o=out[CAT[c]]; print(Y,c,n,{k:(round(v,4) if isinstance(v,float) else v) for k,v in o.items() if k!='cert'},{k:v for k,v in o['cert'].items() if k!='calib'},flush=True)
if not LIM: json.dump(out,open(f'{R}/results/pop_{Y}.json','w'),indent=1)
print(Y,round(time.time()-t0),'s',flush=True)
