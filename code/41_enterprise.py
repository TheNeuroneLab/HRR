"""H14 and composition: the Enterprise file read with habits learned from HMDA. Usage: 41_enterprise.py YEAR threads"""
import sys,json,time; from lib2 import *
Y=int(sys.argv[1]); nb.set_num_threads(int(sys.argv[2])); t0=time.time(); rng=np.random.default_rng(Y+3); QM=5e-6
e=pl.read_parquet(f'{R}/data/pudb/ent/{Y}.parquet').filter((pl.col('same_year_acq')==1)&(pl.col('fed_guarantee_ctf')==1)&pl.col('ltv').is_between(5,110)&(pl.col('upb_orig')>=25000)&(pl.col('property_value')>=25000)&(pl.col('property_value')<1e7)).with_row_index('eid').rename({'upb_orig':'L','property_value':'V','ltv':'rt','term_orig':'term'})
H=sample(Y).with_row_index('xi').filter(pl.col('purch').is_in([1,3])); out=dict(year=Y,n=len(e))
# link the two public files on published fields only (tract, term, both midpoints; the note rate to two decimals because one Enterprise truncates it)
k=['tract','term','L','V']; fl=lambda c:(pl.col(c)*100+1e-6).floor().cast(pl.Int64).alias('rk'); m=e.with_columns(fl('rate_orig')).join(H.with_columns(fl('rate')).select('xi','rk',*k,'r','pts','purch','cat'),on=['rk',*k],how='inner',suffix='_h').filter(((pl.col('purch')==1)==(pl.col('enterprise')==1))&((pl.col('purpose_ctf')==1)==(pl.col('cat')==0))); u=m.filter((pl.len().over('eid')==1)&(pl.len().over('xi')==1))
out['linked_unique']=len(u)/len(e)
for en in (1,2):
    w=u.filter(pl.col('enterprise')==en); a=w['rt'].to_numpy(); r=w['r'].to_numpy(); f=np.abs(r-np.rint(r))>.01; o=dict(n=len(w),links=len(w)/max(int((e['enterprise']==en).sum()),1),agree_nearest=float((a==np.floor(r+.5))[f].mean()),agree_up=float((a==np.ceil(r-1e-6))[f].mean()),agree_down=float((a==np.floor(r+1e-6))[f].mean()),within1=float((np.abs(a-r)<=1).mean()))
    P=w['points'].to_numpy(); Q=w['pts'].to_numpy(); g=(np.nan_to_num(P)>0)&(np.nan_to_num(Q)>0); o.update(points_same=float((np.abs(P-Q)[g]<=1).mean()),points_both=float(g.mean())); out[f'link_{en}']=o
# exposure of the Enterprise format, Fannie Mae (whole per cent, whole dollars); points validated on loans whose amount HMDA certifies
nr=out['link_1']; rule=max(('nearest','up','down'),key=lambda s:nr['agree_'+s]); out['rule']=rule; sh={'nearest':0.,'up':-.5,'down':.5}[rule]; S=.5
F=e.filter((pl.col('enterprise')==1)&(pl.col('L')>=1e5)&(pl.col('rd')==0)); hx=sample(Y).with_row_index('xi'); ok,T,tol=certified(hx); tr=dict(zip(ok.tolist(),zip(T.tolist(),tol.tolist())))
D=np.nan_to_num(F['points'].to_numpy()); out['paying']=float((D>0).mean())
for c in (0,1):
    G=F.filter((pl.col('purpose_ctf')==1)==(c==0)); G=G[np.sort(rng.choice(len(G),min(8000,len(G)),False))]; th=theta(Y,c); L,V,r=[G[a].to_numpy().astype(float) for a in ('L','V','rt')]; D=np.nan_to_num(G['points'].to_numpy()); p0=np.nan_to_num(go(L,V,r+sh,S,th,qmin=QM)[:,1]); s=np.full(len(G),.5); p1=np.nan_to_num(go(L,V,r+sh,S,th,D=D,hD=.5,s=s,qmin=QM)[:,1]); y=D>0
    o=dict(n=len(G),payers=float(y.mean()),ratio_ge90=float((p0>=.9).mean()),both_ge90=float((p1>=.9).mean()),payers_ge90=float((p1[y]>=.9).mean()),payers_ratio_ge90=float((p0[y]>=.9).mean()),payers_ge50=float((p1[y]>=.5).mean()))
    w=u.filter((pl.col('enterprise')==1)&(pl.col('cat')==c)&(pl.col('points')>0)&(pl.col('rd')==0)&pl.col('xi').is_in(list(tr))); 
    if len(w)>100:
        w=w[np.sort(rng.choice(len(w),min(6000,len(w)),False))]; t=np.array([tr[i] for i in w['xi'].to_list()]); L,V,r=[w[a].to_numpy().astype(float) for a in ('L','V','rt')]; n=len(w); s=np.full(n,.5)
        for nm,kw in (('ratio',{}),('both',dict(D=np.nan_to_num(w['points'].to_numpy()),hD=.5,s=s))):
            P=go(L,V,r+sh,S,th,qmin=QM,**kw); g=np.nan_to_num(P[:,1]); h=np.abs(np.nan_to_num(P[:,0])-t[:,0])<=t[:,1]; o['truth_'+nm]=dict(n=n,exact=float(h.mean()),ge90=float((g>=.9).mean()),acc90=float(h[g>=.9].mean()) if (g>=.9).any() else None)
    out[CAT[c]]=o
json.dump(out,open(f'{R}/results/ent_{Y}.json','w'),indent=1); print(json.dumps(out),round(time.time()-t0),'s',flush=True)
