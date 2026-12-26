"""The repair on ALL conventional loans, split by the fees they carry, against an attacker who combines every field and relearns the habits from the repaired file. FHLBank loans verify the answers. Usage: 55_repair_all.py YEAR threads [N]"""
import sys,json,time; from lib8 import *
Y=int(sys.argv[1]); nb.set_num_threads(int(sys.argv[2])); N=int(sys.argv[3]) if len(sys.argv)>3 else 6000; t0=time.time(); rng=np.random.default_rng(Y+55); PY=Y-1 if Y>2018 else 2019
X,Z,_=fhlb(Y); X=X.with_columns(pl.Series('sc',menu_share(X,'cred')),pl.Series('so',menu_share(X.with_columns(pl.when(pl.col('pts').fill_null(0)<=0).then(pl.col('orig')).otherwise(0.).alias('on')),'on')))
Z=Z.join(X.select('lei','sc','so').unique('lei'),on='lei',how='left'); LS=lists(PY); out=dict(year=Y,fee_year=PY); up=lambda r: np.ceil(r-1e-9)-.5
def group(q): d,c=q['pts'].fill_null(0).to_numpy()>0,q['cred'].fill_null(0).to_numpy()>0; return np.where(d&c,3,np.where(d,1,np.where(c,2,0)))
GN=['neither','points','credits','both']; RULES={'now':(False,''),'three fields':(True,'DO'),'four fields':(True,'DOC'),'five fields':(True,'DOCT')}
for c in (0,1):
    x=X.filter(pl.col('cat')==c); n=len(x); i=rng.choice(n,N+8000,False); S=x[np.sort(i[:N])]; E=x[np.sort(i[N:])]; F=Z.filter(pl.col('cat')==c); 
    if len(F)>5000: F=F[np.sort(rng.choice(len(F),5000,False))]
    A=F['A'].to_numpy(); o=dict(n=N,n_fhlb=len(F)); th=theta(Y,c); gS,gF=group(S),group(F); o['mix']={GN[k]:float((gS==k).mean()) for k in range(4)}
    cS,cF,cE=[channels(q,LS) for q in (S,F,E)]; past=theta(PY,c)
    for nm,(ra,ru) in RULES.items():
        e={}
        for who in (('same','relearned') if ra else ('same',)):
            t=th
            if who=='relearned': L,V,r,d=arrays(E); t,ll=relearn((L,V,up(r)),.5,past,coarse(cE,ru)); 
            g={}
            for w,q,ch,gr in (('all',S,cS,gS),('fhlb',F,cF,gF)):
                L,V,r,d=arrays(q); P=run8(L,V,up(r) if ra else r,.5 if ra else half(d),t,coarse(ch,ru))[0]; p=np.nan_to_num(P[:,1]); hit=np.abs(P[:,0]-A)<.5 if w=='fhlb' else None
                f=lambda b: dict(n=int(b.sum()),ge90=float((p[b]>=.9).mean()),ge50=float((p[b]>=.5).mean()),mean=float(p[b].mean()),**({} if hit is None else dict(exact=float(hit[b].mean()),n90=int((p[b]>=.9).sum()),acc90=float(hit[b&(p>=.9)].mean()) if (b&(p>=.9)).any() else None))) if b.sum()>=50 else None
                g[w]=dict(total=f(np.ones(len(p),bool)),**{GN[k]:f(gr==k) for k in range(4)})
            e[who]=g
        o[nm]=e
    out[CAT[c]]=o
json.dump(out,open(f'{R}/results/rall_{Y}.json','w'),indent=1)
for c in CAT[:2]:
    print(Y,c,{k:round(v,3) for k,v in out[c]['mix'].items()})
    for nm in RULES:
        for who,g in out[c][nm].items(): print('  %-13s %-9s'%(nm,who),{k:round(100*v['ge90'],2) for k,v in g['all'].items() if v},'| FHLB exact',{k:(round(100*v['exact'],1),round(100*v['ge90'],1),v['acc90'] and round(100*v['acc90'],1)) for k,v in g['fhlb'].items() if v})
print(round(time.time()-t0),'s',flush=True)
