"""H11: non-learning baselines, ablations and supervised upper bounds on certified loans. Usage: 34_baselines.py YEAR threads"""
import sys,json,time; from lib2 import *
Y=int(sys.argv[1]); nb.set_num_threads(int(sys.argv[2])); t0=time.time(); out=dict(year=Y); X=sample(Y); fh=ama().filter((pl.col('ny')!=Y)&(pl.col('mt')==0)&(pl.col('A')>=25000)) if Y else None
def flat(p): p=p/p.sum(); return np.tile(p,(3,1))
for c in (0,1):
    rng=np.random.default_rng(Y+11*c); x=X.filter(pl.col('cat')==c); th=theta(Y,c); ok,T,tol=certified(x); i=np.sort(rng.choice(len(ok),min(12000,len(ok)),False)); q=x[ok[i]]; T,tol=T[i],tol[i]; L,V,r,d=arrays(q); lb=L-5000; kl=np.array([cls(b) for b in lb]); h=half(d)
    acc=lambda e: float((np.abs(np.nan_to_num(e)-T)<=tol).mean()); o=dict(n=len(q)); no=dict(tg=np.zeros(0),tw=np.zeros(0))
    o['midpoint']=acc(L); o['mode']=acc(lb+np.array([th['pL'][k].argmax() for k in range(3)])[kl]); o['ratio_mid']=acc(np.rint(r*V/100/1000)*1000); o['ratio_mid_100']=acc(np.rint(r*V/100/100)*100)
    def run(t,**k): P=go(L,V,r,h,t,**k); g=np.nan_to_num(P[:,1]); e=np.abs(np.nan_to_num(P[:,0])-T)<=tol; return dict(exact=float(e.mean()),ge90=float((g>=.9).mean()),acc90=float(e[g>=.9].mean()) if (g>=.9).any() else None)
    uni=np.ones(M); v1k=np.zeros(M); v1k[::1000]=1; l50=np.zeros(M); l50[::50]=1; l1k=np.zeros(M); l1k[::1000]=1; base=np.full(M,.1/M); base[::1000]+=.4/10; base[::100]+=.3/100; base[::10]+=.2/1000
    n0=dict(th,om=0.); o['uniform']=run(dict(n0,pV=flat(uni),pL=flat(uni)),**no); o['lattice_1000_50']=run(dict(n0,pV=flat(v1k),pL=flat(l50)),**no); o['lattice_1000_1000']=run(dict(n0,pV=flat(v1k),pL=flat(l1k)),**no); o['hand_prior']=run(dict(n0,pV=flat(base),pL=flat(base)),**no)
    o['full']=run(th)
    o['no_ratio_first']=None; o['one_class']=run(dict(th,pV=flat(np.bincount([cls(b) for b in V-5000],minlength=3)/len(V)@th['pV']),pL=flat(np.bincount(kl,minlength=3)/len(L)@th['pL'])))
    # refit without the ratio-first component
    s=x[np.sort(rng.choice(len(x),30000,False))]; t=fit(*arrays(s),it=10,om0=0.); o['no_ratio_first']=run(dict(t,om=t['om']),**no); o['om_check']=float(t['om'])
    # supervised amount habits: certified loans of OTHER lenders (two folds by lender), and exact FHLBank endings of OTHER years
    allq=x[ok]; Ta=certified(x)[1]; le=allq['lei'].to_numpy(); ul=rng.permutation(np.unique(le)); f1=np.isin(le,ul[::2]); E=np.zeros(len(q),bool); g9=np.zeros(len(q),bool)
    for fo in (True,False):
        tr=f1!=fo; H=np.zeros((3,M)); b=allq['L'].to_numpy()[tr]-5000; np.add.at(H,(np.array([cls(v) for v in b]),(Ta[tr]-b).astype(int).clip(0,M-1)),1); H=(H+200*H.sum(0)/H.sum())/(H.sum(1,keepdims=True)+200); H=.98*H+.02/M
        j=np.flatnonzero(f1[i]==fo); P=go(L[j],V[j],r[j],h[j],dict(th,pL=H)); E[j]=np.abs(np.nan_to_num(P[:,0])-T[j])<=tol[j]; g9[j]=np.nan_to_num(P[:,1])>=.9
    o['supervised_fees']=dict(exact=float(E.mean()),ge90=float(g9.mean()),acc90=float(E[g9].mean()))
    e=np.rint(fh.filter((pl.col('pu')==1)==(c==0))['A'].to_numpy()); b=np.floor(e/M)*M; H=np.zeros((3,M)); np.add.at(H,(np.array([cls(v) for v in b]),(e-b).astype(int)),1); H=.98*H/H.sum(1,keepdims=True)+.02/M; o['supervised_fhlb']=run(dict(th,pL=H))
    out[CAT[c]]=o; print(Y,CAT[c],{k:(round(v['exact'],3),round(v['ge90'],3)) if isinstance(v,dict) else (round(v,3) if isinstance(v,float) else v) for k,v in o.items()},round(time.time()-t0),'s',flush=True)
json.dump(out,open(f'{R}/results/base_{Y}.json','w'),indent=1)
