"""Two more attacks on the repaired file. (A) The sister Enterprise file (points in whole dollars) is linked to the repaired HMDA file; what if both follow the same rule? (B) Boosted trees trained on repaired records with known amounts. Usage: 63_adaptive.py YEAR threads"""
import sys,json,time,os; from lib8 import *; import lightgbm as lgb; from sklearn.isotonic import IsotonicRegression
Y=int(sys.argv[1]); nt=int(sys.argv[2]); nb.set_num_threads(nt); rng=np.random.default_rng(Y+63); PY=Y-1 if Y>2018 else 2019; t0=time.time(); out=dict(year=Y); up=lambda r: np.ceil(r-1e-9)-.5
X,Z,_=fhlb(Y); X=X.drop('xi',strict=False).with_columns(pl.Series('sc',menu_share(X,'cred')),pl.Series('so',menu_share(X.with_columns(pl.when(pl.col('pts').fill_null(0)<=0).then(pl.col('orig')).otherwise(0.).alias('on')),'on'))).with_row_index('xi')
ok,T,tol=certified(X); TR=np.zeros(len(X)); TR[ok]=T; TL=np.zeros(len(X)); TL[ok]=tol; LS=lists(PY)
f=f'{R}/data/pudb/ent/{Y}.parquet'
ONLY=len(sys.argv)>3 and sys.argv[3]=='boost'   # keep the stored Enterprise results
if ONLY: out=json.load(open(f'{R}/results/adapt_{Y}.json'))
if os.path.exists(f) and not ONLY:
    e=pl.read_parquet(f).filter((pl.col('same_year_acq')==1)&(pl.col('fed_guarantee_ctf')==1)&pl.col('ltv').is_between(5,110)&(pl.col('upb_orig')>=25000)&(pl.col('property_value')>=25000)&(pl.col('property_value')<1e7)).with_row_index('eid').rename({'upb_orig':'L','property_value':'V','term_orig':'term'}).select('eid','enterprise','purpose_ctf','tract','term','L','V','rate_orig',pl.col('points').alias('ep'))
    fl=lambda c:(pl.col(c)*100+1e-6).floor().cast(pl.Int64).alias('rk'); H=X.filter(pl.col('purch').is_in([1,3])); k=['tract','term','L','V']
    m=e.with_columns(fl('rate_orig')).join(H.with_columns(fl('rate')).select('xi','rk',*k,'purch','cat'),on=['rk',*k],how='inner').filter(((pl.col('purch')==1)==(pl.col('enterprise')==1))&((pl.col('purpose_ctf')==1)==(pl.col('cat')==0))); u=m.filter((pl.len().over('eid')==1)&(pl.len().over('xi')==1)); out['linked']=len(u)
    for c in (0,1):
        w=u.filter(pl.col('cat')==c); w=w[np.sort(rng.choice(len(w),min(6000,len(w)),False))]; q=X[w['xi'].to_numpy()]; ch=coarse(channels(q,LS),'DOCT'); L,V,r,d=arrays(q); th=theta(Y,c); D=ch['D']; E_=np.nan_to_num(w['ep'].to_numpy()); use=(D>0)&(np.abs(E_-D)<=51); t=TR[w['xi'].to_numpy()]; tl=TL[w['xi'].to_numpy()]
        def run(D2,h2):  # points known to different precision: solve the two groups apart
            p=np.zeros(len(q)); H_=p.copy()
            for g,h in ((use,h2),(~use,50.)):
                if g.sum()==0: continue
                cg={k:(v[g] if isinstance(v,np.ndarray) and len(v)==len(q) else v) for k,v in ch.items()}; cg['D']=D2[g]; cg['hD']=h; P=run8(L[g],V[g],up(r[g]),.5,th,cg)[0]; p[g]=np.nan_to_num(P[:,1]); H_[g]=P[:,0]
            return H_,p
        o=dict(n=len(q),payers=float((D>0).mean()))
        for nm,(D2,h2) in dict(alone=(D,50.),enterprise=(np.where(use,E_,D),.5),same_rule=(D,50.)).items():
            if nm=='same_rule': o[nm]=o['alone']; continue
            H_,p=run(D2,h2); y=D>0; v=(t>0); hit=np.abs(H_-t)<=np.maximum(tl,.5); o[nm]=dict(ge90=float((p>=.9).mean()),payers90=float((p[y]>=.9).mean()),n_cert=int(v.sum()),exact=float(hit[v].mean()) if v.any() else None,acc90=float(hit[v&(p>=.9)].mean()) if (v&(p>=.9)).sum()>=20 else None)
        out['ent_'+CAT[c]]=o; print(Y,c,o,round(time.time()-t0),'s',flush=True)
@nb.njit
def feat(L,V,r,D,C,O):
    n=len(L); F=np.zeros((n*100,14)); S=(10000,5000,1000,500,100)
    for i in range(n):
        for j in range(100):
            l=L[i]-5000+100*j; hi=100*l/max(r[i]-1,1e-6); lo=100*l/r[i]; a=max(lo,V[i]-5000); b=min(hi,V[i]+4999); g=F[i*100+j]; g[0]=5
            for k in range(5):
                if l%S[k]==0: g[0]=k; break
            g[1]=9; g[2]=b-a
            if b>=a:
                for k in range(5):
                    if np.floor(b/S[k])*S[k]>=a: g[1]=k; break
            for z,(x) in enumerate((D[i],C[i])):
                g[3+z]=-1
                if x>0: g[3+z]=abs(x-np.round(x*800/l)*l/800); g[5+z]=x/l*100
            g[7]=l%100000; g[8]=r[i]; g[9]=L[i]; g[10]=V[i]; g[11]=O[i]-max(D[i],0) if O[i]>=0 else -1; g[12]=r[i]%5; g[13]=j
    return F
def prep(q): ch=coarse(channels(q,LS),'DOCT'); L,V,r,d=arrays(q); return feat(L,V,np.ceil(r-1e-9),ch['D'],ch['C'],ch['O']).astype(np.float32),(L[:,None]-5000+100*np.arange(100)[None])
def sm(z,t): z=z.reshape(-1,100)*t; e=np.exp(z-z.max(1,keepdims=True)); return e/e.sum(1,keepdims=True)
for c in (0,1):
    k=np.flatnonzero(X['cat'].to_numpy()[ok]==c); lei=X['lei'].to_numpy()[ok[k]]; u=np.unique(lei); rng.shuffle(u); te=np.isin(lei,u[:len(u)//2]); a=k[~te]; a=rng.choice(a,min(10000,len(a)),False); la=X['lei'].to_numpy()[ok[a]]; vu=np.unique(la); rng.shuffle(vu); isv=np.isin(la,vu[:max(len(vu)//5,1)]); a=np.r_[a[~isv],a[isv]]; cut=int((~isv).sum()); b=k[te]; b=np.sort(rng.choice(b,min(4000,len(b)),False)); F,A=prep(X[ok[a]]); y=(np.abs(A-T[a][:,None])<=tol[a][:,None]); has=y.any(1); tr=np.repeat(has&(np.arange(len(a))<cut),100); vl=has&(np.arange(len(a))>=cut)
    md=lgb.train(dict(objective='binary',learning_rate=.1,num_leaves=31,min_data_in_leaf=500,num_threads=nt,verbose=-1,seed=1),lgb.Dataset(F[tr],y.ravel()[tr].astype(int)),150); zv=md.predict(F[np.repeat(vl,100)],raw_score=True); t=max(np.arange(.3,2.01,.1),key=lambda t: np.log(np.maximum((sm(zv,t)*y[vl]).sum(1),1e-9)).mean()); pv=sm(md.predict(F[np.repeat(np.arange(len(a))>=cut,100)],raw_score=True),t); iv=np.arange(cut,len(a)); hv=np.abs(A[iv,pv.argmax(1)]-T[a][iv])<=tol[a][iv]; iso=IsotonicRegression(out_of_bounds='clip').fit(pv.max(1),hv); o={}   # confidence calibrated on held-out lenders
    for nm,q,tt,tl in (('cert',X[ok[b]],T[b],tol[b]),('fhlb',None,None,None)):
        if nm=='fhlb': q=Z.filter(pl.col('cat')==c); q=q[np.sort(rng.choice(len(q),min(4000,len(q)),False))].join(X.select('lei','sc','so').unique('lei'),on='lei',how='left'); tt=q['A'].to_numpy(); tl=np.full(len(q),.5)
        G,B=prep(q); p=sm(md.predict(G,raw_score=True),t); j=p.argmax(1); h=np.abs(B[np.arange(len(q)),j]-tt)<=tl; mx=iso.predict(p.max(1)); o[nm]=dict(ge50=float((mx>=.5).mean()),n=len(q),exact=float(h.mean()),ge90=float((mx>=.9).mean()),n90=int((mx>=.9).sum()),acc90=float(h[mx>=.9].mean()) if (mx>=.9).sum()>=20 else None)
    out['boost_'+CAT[c]]=o; print(Y,c,'boost',o,round(time.time()-t0),'s',flush=True)
json.dump(out,open(f'{R}/results/adapt_{Y}.json','w'),indent=1)
