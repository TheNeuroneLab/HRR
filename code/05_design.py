"""Degrade the published ratio of certified loans and attack again; leakage bits; shuffled-ratio falsification. Usage: 05_design.py YEAR CATEGORY threads"""
import sys,json,time; from core import *
Y=int(sys.argv[1]); nb.set_num_threads(int(sys.argv[3])); rng=np.random.default_rng(Y+7); out=dict(year=Y); t0=time.time()
full=load(Y).filter((pl.col('type')==1)&pl.col('inbox'))
for c in (int(sys.argv[2]),):
    x=full.filter(pl.col('cat')==c); D=np.nan_to_num(x['pts'].to_numpy()); L=x['L'].to_numpy(); T,C,Q=points_truth(L,D,8,1); has=(D>0)&(L>=1e5)
    g=x.with_columns(pl.Series('h',C>0)).filter(pl.Series(has)).group_by('lei').agg(pl.len().alias('n'),pl.col('h').mean()).filter((pl.col('n')>=50)&(pl.col('h')>.95))
    ok=np.flatnonzero(x['lei'].is_in(g['lei'].to_list()).to_numpy()&(C==1)&(L>=1e5)&(x['d'].to_numpy()==3)); ok=np.sort(rng.choice(ok,min(8000,len(ok)),False))
    tr=x[np.sort(rng.choice(np.flatnonzero(x['d'].to_numpy()==3),20000,False))]; o={}
    Lt,Vt,rt,_=arrays(tr); Le,Ve,re,_=arrays(x[ok]); tol=np.ceil(.5/Q[ok])+.5; t=T[ok]
    def run(ft,name,d=None,step=None):
        # publication rule applied to both the training file and the certified loans; attacker knows the rule
        a,b=ft(rt),ft(re); dd=np.full(len(a),d); de_=np.full(len(b),d); k=(a>5)&(a<110)
        best=None
        for om0 in ((.3,) if d>=2 else (.3,0.)):   # attacker with and without the assumption that the published value is the exact target ratio
            th=fit(Lt[k],Vt[k],a[k],dd[k],it=8,om0=om0); O=post(Le,Ve,np.clip(b,5.001,110),de_,th); h=np.abs(O[:,0]-t)<=tol
            if best is None or h.mean()>best[1].mean(): best=(O,h)
        O,h=best
        o[name]=dict(exact=float(h.mean()),post=float(O[:,1].mean()),ge90=float((O[:,1]>=.9).mean()),right90=float((h&(O[:,1]>=.9)).mean()),ent=float(np.nanmean(O[:,6])),mae=float(np.abs(O[:,0]-t).mean()),err=float(np.abs(b-re).mean()),keep80=float(((b>80)==(re>80)).mean()))
    for d in (3,2,1,0): run(lambda z,d=d: np.round(z,d),f'dec{d}',d)
    run(lambda z: np.round(z/2)*2/1.0,'grid2',-0.30103); run(lambda z: np.round(z/5)*5/1.0,'grid5',-0.69897)
    # falsification: give each certified loan the ratio of another loan of the same two bins
    key=(Le*1e8+Ve).astype(np.int64); od=np.lexsort((rng.random(len(key)),key)); ks=key[od]; sh=np.arange(len(key)); st=np.flatnonzero(np.r_[True,ks[1:]!=ks[:-1],True])
    moved=np.zeros(len(key),bool)
    for i,j in zip(st[:-1],st[1:]):
        if j-i>1: q=od[i:j]; sh[q]=np.roll(q,1); moved[q]=True
    th=fit(Lt,Vt,rt,np.full(len(rt),3),it=8); a=post(Le[moved],Ve[moved],re[moved],np.full(moved.sum(),3),th); b=post(Le[moved],Ve[moved],re[sh][moved],np.full(moved.sum(),3),th)
    kl=np.array([cls(z) for z in Le[moved]-5000]); mode=np.array([np.argmax(th['pL'][k]) for k in range(3)])[kl]+Le[moved]-5000
    o['shuffle']=dict(n=int(moved.sum()),true=float((np.abs(a[:,0]-t[moved])<=tol[moved]).mean()),shuffled=float((np.abs(b[:,0]-t[moved])<=tol[moved]).mean()),mode=float((np.abs(mode-t[moved])<=tol[moved]).mean()))
    # model-free leakage: entropy of the published ratio within the two bins (Miller-Madow), cells with 200+ loans
    y=x.filter(pl.col('d')==3).with_columns((pl.col('r')*1000).round().cast(pl.Int64).alias('ri')); w=y.group_by('L','V').len().filter(pl.col('len')>=200); y=y.join(w,on=['L','V']); q=y.group_by('L','V','ri').agg(pl.len().alias('m')); q=q.join(w,on=['L','V']).with_columns((-(pl.col('m')/pl.col('len'))*(pl.col('m')/pl.col('len')).log(2)).alias('e'))
    z=q.group_by('L','V').agg(pl.col('e').sum(),pl.col('len').first(),pl.len().alias('k')).with_columns((pl.col('e')+(pl.col('k')-1)/(2*np.log(2)*pl.col('len'))).alias('H')); o['leak_bits']=dict(cells=len(z),loans=int(z['len'].sum()),bits=float((z['H']*z['len']).sum()/z['len'].sum()))
    out[CAT[c]]=o; print(Y,CAT[c],{k:round(v['exact'],3) for k,v in o.items() if 'exact' in v},o['shuffle'],o['leak_bits'],round(time.time()-t0),'s',flush=True)
json.dump(out,open(f'{R}/results/design_{Y}_{c}.json','w'),indent=1)
