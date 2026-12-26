"""What both bins and the habits reveal about the amount when no ratio, or a ratio of midpoints, is published. Usage: 39_floor.py YEAR threads"""
import sys,json; from lib2 import *
Y=int(sys.argv[1]); nb.set_num_threads(int(sys.argv[2])); X=sample(Y); out=dict(year=Y)
for c in (0,1):
    rng=np.random.default_rng(Y+900+c); th=theta(Y,c); x=X.filter((pl.col('cat')==c)&(pl.col('d')==3)); ok,T,tol=certified(x); i=np.sort(rng.choice(len(ok),min(4000,len(ok)),False)); pay=x.filter((pl.col('pts')>0)&(pl.col('L')>=1e5)); S=pay[np.sort(rng.choice(len(pay),min(4000,len(pay)),False))]; o={}
    for nm,z in (('cert',x[ok[i]]),('pay',S)):
        L,V,_,_=arrays(z); a,b=100*(L-5000)/(V+5000),100*(L+5000)/(V-5000); P=go(L,V,(a+b)/2,(b-a)/2,th,qmin=5e-6); g=np.nan_to_num(P[:,1]); o[nm+'_ge90']=float((g>=.9).mean()); o[nm+'_max']=float(g.max())
        if nm=='cert': o['exact']=float((np.abs(np.nan_to_num(P[:,0])-T[i])<=tol[i]).mean())
    rng=np.random.default_rng(Y+11*c); x=X.filter(pl.col('cat')==c); ok,T,tol=certified(x); i=np.sort(rng.choice(len(ok),min(12000,len(ok)),False)); L,V,_,_=arrays(x[ok[i]]); a,b=100*(L-5000)/(V+5000),100*(L+5000)/(V-5000); P=go(L,V,(a+b)/2,(b-a)/2,th,qmin=5e-6)   # same loans as 34_baselines.py
    o['base_exact']=float((np.abs(np.nan_to_num(P[:,0])-T[i])<=tol[i]).mean()); o['base_ge90']=float((np.nan_to_num(P[:,1])>=.9).mean())
    out[CAT[c]]=o
json.dump(out,open(f'{R}/results/floor_{Y}.json','w'),indent=1); print(Y,{k:{a:round(b,3) for a,b in v.items()} for k,v in out.items() if k!='year'},flush=True)
