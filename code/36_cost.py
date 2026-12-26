"""H13: how many public records the attacker needs, transfer between years, run time. Usage: 36_cost.py YEAR CAT threads"""
import sys,json,time; from lib2 import *
Y,c=int(sys.argv[1]),int(sys.argv[2]); nt=int(sys.argv[3]); nb.set_num_threads(nt); t0=time.time(); rng=np.random.default_rng(Y+40+c); X=load(Y).filter((pl.col('type')==1)&pl.col('inbox')); x=X.filter(pl.col('cat')==c); ok,T,tol=certified(x); i=np.sort(rng.choice(len(ok),min(6000,len(ok)),False)); q=x[ok[i]]; T,tol=T[i],tol[i]; A=arrays(q); B=arrays(x); free=np.setdiff1d(np.arange(len(x)),ok[i])
def ev(th): P=post(*A,th); e=np.abs(np.nan_to_num(P[:,0])-T)<=tol; g=np.nan_to_num(P[:,1])>=.9; return [float(e.mean()),float(g.mean()),float(e[g].mean()) if g.any() else None]
fit(*[b[free[:200]] for b in B],it=1); ev(theta(Y,c)); out=dict(year=Y,cat=c,threads=nt,n=len(q),learn={},transfer={}); u=time.time(); ev(theta(Y,c)); out['sec_per_1000']=1000*(time.time()-u)/len(q)
for n,k in ((100,3),(300,3),(1000,3),(3000,2),(10000,1),(30000,1)):
    res=[]; tm=[]
    for _ in range(k): s=rng.choice(free,n,False); u=time.time(); th=fit(*[b[s] for b in B],it=10); tm.append(time.time()-u); res.append(ev(th))
    out['learn'][n]=dict(exact=float(np.mean([r[0] for r in res])),lo=min(r[0] for r in res),hi=max(r[0] for r in res),ge90=float(np.mean([r[1] for r in res])),acc90=float(np.mean([r[2] or np.nan for r in res])),fit_sec=float(np.mean(tm)))
for y in range(2018,2026): out['transfer'][y]=ev(theta(y,c))
json.dump(out,open(f'{R}/results/cost_{Y}_{c}.json','w'),indent=1); print(Y,c,'sec/1000',round(out['sec_per_1000'],3),{k:(round(v['exact'],3),round(v['ge90'],3),round(v['fit_sec'],1)) for k,v in out['learn'].items()},'transfer',{k:round(v[0],3) for k,v in out['transfer'].items()},round(time.time()-t0),'s',flush=True)
