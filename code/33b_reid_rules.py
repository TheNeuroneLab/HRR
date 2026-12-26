"""H10 on certified loans of the whole country, and re-identification after each defence (certified and FHLBank-independent). Adversary: tract, year, exact amount, conventional first lien.
The target's amount is certified by its fee, so the fee is used by the attacker only in the '+points' rows. Usage: 33_reid.py YEAR threads"""
import sys,json,time; from lib2 import *
Y=int(sys.argv[1]); nb.set_num_threads(int(sys.argv[2])); t0=time.time(); rng=np.random.default_rng(Y+77); X=sample(Y).with_row_index('xi'); QM=5e-6
allh=pl.read_parquet(f'{R}/data/parquet/{Y}.parquet').filter((pl.col('lien')==1)&(pl.col('type')==1)).group_by('tract','L').len().rename({'len':'k'})
ok,T,tol=certified(X); keep=(X['tract'].str.len_chars()==11).to_numpy()[ok]&(tol<=1.5); ok,T=ok[keep],T[keep]          # points of at least 1/2 %: the unique fit is exact to the dollar
i=np.sort(rng.choice(len(ok),min(12000,len(ok)),False)); z=X[ok[i]].select('xi','tract','L').rename({'xi':'true'}).with_columns(pl.Series('A',T[i])).with_row_index('t').join(allh,on=['tract','L'],how='left')
j=z.join(X.select('xi','tract','L'),on=['tract','L'],how='inner'); q=X[j['xi'].to_numpy()].with_columns(pl.Series('A',j['A'])); K=z['k'].to_numpy().astype(float); kin=np.bincount(j['t'].to_numpy(),minlength=len(z)); miss=K-kin; tid=j['t'].to_numpy(); is_=(j['xi']==j['true']).to_numpy(); cat=q['cat'].to_numpy()
ce=lambda r: np.ceil(r-1e-9)-.5; out=dict(year=Y,n=len(z),shared=float((K>=2).mean()),rows={})
def D(y,st): d=np.nan_to_num(y['pts'].to_numpy()).astype(float); return d if st is None else np.floor(d/st+.5)*st
rules={'five':('5',0),'five+100':('5',100.),'two':('2',0),'two+100':('2',100.),'whole+pct':('u',0)}
for nm,(a,p) in rules.items():
    s=np.zeros(len(q))
    for c in (0,1):
        w=np.flatnonzero(cat==c); y=q[w]; L,V,r,d=arrays(y); kw=dict(At=y['A'].to_numpy(),qmin=QM)
        if p: kw.update(D=D(y,None if p=='c' else p),hD=.005 if p=='c' else p/2,s=y['s'].to_numpy())
        s[w]=go(L,V,*({'u':(ce(r),.5),'5':(np.ceil(r/5-1e-9)*5-2.5,2.5),'2':(np.ceil(r/2-1e-9)*2-1,1.)}[a]),theta(Y,c),**kw)[:,2]
    mx=np.zeros(len(z)); np.maximum.at(mx,tid,s); S=np.bincount(tid,s,len(z))+miss*1e-3; tie=np.bincount(tid,(s>=mx[tid]*(1-1e-9)),len(z)); true=np.zeros(len(z)); true[tid[is_]]=s[is_]; win=(true>=mx*(1-1e-9))/tie; conf=mx/S
    f=lambda w: dict(n=int(w.sum()),k=float(K[w].mean()),bins=float((1/K[w]).mean()),attack=float(win[w].mean()),conf90=float((conf[w]>=.9).mean()),right90=float(win[w&(conf>=.9)].mean()) if (w&(conf>=.9)).any() else None)
    out['rows'][nm]=dict(all=f(K>=1),shared=f(K>=2),k2=f(K==2),k3_5=f((K>=3)&(K<=5)),k6_10=f((K>=6)&(K<=10)),k11=f(K>10))
json.dump(out,open(f'{R}/results/reidb_{Y}.json','w'),indent=1); print(Y,len(z),'shared',round(out['shared'],3),{k:tuple(round(v['shared'][m],3) for m in ('bins','attack','conf90','right90')) if v['shared']['right90'] is not None else v['shared'] for k,v in out['rows'].items()},round(time.time()-t0),'s',flush=True)
