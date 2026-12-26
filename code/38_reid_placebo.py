"""Checks of the re-identification test on certified loans. (a) 1/k among candidates with a usable ratio; (b) attacker with BOTH bins, loan category and all habits but no ratio (also what a ratio of midpoints would leave);
(c) placebo: the known amount is that of an unrelated certified loan in the same loan bin, so nothing should beat chance. Usage: 38_reid_placebo.py YEAR threads"""
import sys,json,time; from lib2 import *
Y=int(sys.argv[1]); nb.set_num_threads(int(sys.argv[2])); t0=time.time(); rng=np.random.default_rng(Y+77); X=sample(Y).with_row_index('xi')
allh=pl.read_parquet(f'{R}/data/parquet/{Y}.parquet').filter((pl.col('lien')==1)&(pl.col('type')==1)).group_by('tract','L').len().rename({'len':'k'})
ok,T,tol=certified(X); keep=(X['tract'].str.len_chars()==11).to_numpy()[ok]&(tol<=1.5); ok,T=ok[keep],T[keep]; i=np.sort(rng.choice(len(ok),min(12000,len(ok)),False))
z=X[ok[i]].select('xi','tract','L').rename({'xi':'true'}).with_columns(pl.Series('A',T[i])).with_row_index('t').join(allh,on=['tract','L'],how='left')
Lb=z['L'].to_numpy(); B=np.random.default_rng(Y); pool=X['L'].to_numpy()[ok]; o=np.argsort(pool,kind='stable'); ps=pool[o]; lo=np.searchsorted(ps,Lb,'left'); hi=np.searchsorted(ps,Lb,'right'); A2=T[o[lo+(B.random(len(z))*(hi-lo)).astype(int)]]   # an unrelated certified amount of the same bin
j=z.join(X.select('xi','tract','L'),on=['tract','L'],how='inner'); q=X[j['xi'].to_numpy()]; tid=j['t'].to_numpy(); K=z['k'].to_numpy().astype(float); kin=np.bincount(tid,minlength=len(z)); miss=K-kin; is_=(j['xi']==j['true']).to_numpy(); cat=q['cat'].to_numpy(); w=K>=2
out=dict(year=Y,bins=float((1/K[w]).mean()),bins_usable=float((1/kin[w]).mean()),unusable=float(miss[w].sum()/K[w].sum()))
def score(kind,A):
    s=np.zeros(len(q))
    for c in (0,1):
        k=np.flatnonzero(cat==c); L,V,r,d=arrays(q[k]); a=A[tid[k]]
        if kind=='ratio': h=half(d)
        else: lo_,hi_=100*(L-5000)/(V+5000),100*(L+5000)/(V-5000); r,h=(lo_+hi_)/2,(hi_-lo_)/2
        s[k]=go(L,V,r,h,theta(Y,c),At=a,qmin=5e-6)[:,2]
    mx=np.zeros(len(z)); np.maximum.at(mx,tid,s); S=np.bincount(tid,s,len(z))+miss*1e-3; tie=np.bincount(tid,(s>=mx[tid]*(1-1e-9)),len(z)); t=np.zeros(len(z)); t[tid[is_]]=s[is_]; win=(t>=mx*(1-1e-9))/tie; cf=mx/S
    return dict(right=float(win[w].mean()),conf90=float((cf[w]>=.9).mean()),right90=float(win[w&(cf>=.9)].mean()) if (w&(cf>=.9)).any() else None)
A=z['A'].to_numpy(); out['ratio']=score('ratio',A); out['bothbins']=score('mid',A); out['placebo']=score('ratio',A2)
json.dump(out,open(f'{R}/results/plac_{Y}.json','w'),indent=1); print({k:(round(v,3) if isinstance(v,float) else v if not isinstance(v,dict) else {a:round(b,3) for a,b in v.items() if b is not None}) for k,v in out.items()},round(time.time()-t0),'s',flush=True)
