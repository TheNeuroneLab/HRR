"""Record search on certified loans when origination charges are published as well. Usage: 51_reid_repair.py YEAR threads"""
import sys,json; from lib4 import *
Y=int(sys.argv[1]); nb.set_num_threads(int(sys.argv[2])); rng=np.random.default_rng(Y+77); X=sample(Y).with_row_index('xi'); fd=fees(Y-1 if Y>2018 else 2019); allh=pl.read_parquet(f'{R}/data/parquet/{Y}.parquet').filter((pl.col('lien')==1)&(pl.col('type')==1)).group_by('tract','L').len().rename({'len':'k'})
ok,T,tol=certified(X); keep=(X['tract'].str.len_chars()==11).to_numpy()[ok]&(tol<=1.5); ok,T=ok[keep],T[keep]; i=np.sort(rng.choice(len(ok),min(12000,len(ok)),False))
z=X[ok[i]].select('xi','tract','L').rename({'xi':'true'}).with_columns(pl.Series('A',T[i])).with_row_index('t').join(allh,on=['tract','L'],how='left'); j=z.join(X.select('xi','tract','L'),on=['tract','L'],how='inner'); q=X[j['xi'].to_numpy()]; t=j['t'].to_numpy(); K=z['k'].to_numpy().astype(float); miss=K-np.bincount(t,minlength=len(z)); is_=(j['xi']==j['true']).to_numpy(); cat=q['cat'].to_numpy(); a=j['A'].to_numpy(); u=K>=2; rnd=lambda D: np.floor(D/100+.5)*100; out=dict(year=Y)
for rule in ('dec3|cents|none','up1|hundred|cents','up1|hundred|hundred','up1|hundred|none'):
    ra,pt,oo=rule.split('|'); s=np.zeros(len(q))
    for c in (0,1):
        w=np.flatnonzero(cat==c); y=q[w]; L,V,r,d=arrays(y); D=np.nan_to_num(y['pts'].to_numpy()); O=np.nan_to_num(y['orig'].to_numpy(),nan=-1.); O=np.where(D>0,O,-1); rr,h=(r,half(d)) if ra=='dec3' else (np.ceil(r-1e-9)-.5,.5); kw=dict(s=y['s'].to_numpy()); kw.update(D=np.where(D>0,D if pt=='cents' else rnd(D),-1.),hD=.005 if pt=='cents' else 50.)
        if oo!='none': Fs,wF,al=attach(y,fd); kw.update(Or=np.where(O>=0,O if oo=='cents' else rnd(O),-1.),hO=.005 if oo=='cents' else 50.,Fs=Fs,wF=wF,a=al)
        P=K4(L,V,rr,h,theta(Y,c),At=a[w],**kw); s[w]=np.nan_to_num(P[:,3]/P[:,2])
    mx=np.zeros(len(z)); np.maximum.at(mx,t,s); S=np.bincount(t,s,len(z))+miss*1e-3; tie=np.maximum(np.bincount(t,(s>=mx[t]*(1-1e-9)),len(z)),1); own=np.zeros(len(z)); own[t[is_]]=s[is_]; win=(own>=mx*(1-1e-9))/tie; cf=mx/S; out[rule]=dict(n=int(u.sum()),right=float(win[u].mean()),conf90=float((cf[u]>=.9).mean()),right90=float(win[u&(cf>=.9)].mean()))
json.dump(out,open(f'{R}/results/rrep_{Y}.json','w'),indent=1); print({k:(v if not isinstance(v,dict) else {a:round(b,3) for a,b in v.items()}) for k,v in out.items()},flush=True)
