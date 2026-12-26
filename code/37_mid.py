"""Utility of a ratio computed from the published midpoints (adds nothing to the bins), of the round-up rules, and external check without the LTV key. Usage: 37_mid.py YEAR threads"""
import sys,json,time; from lib2 import *
Y=int(sys.argv[1]); nb.set_num_threads(int(sys.argv[2])); rng=np.random.default_rng(Y+5); X=sample(Y); out=dict(year=Y)
for c in (0,1):
    z=X.filter((pl.col('cat')==c)&pl.col('rate').is_between(1,15)); z=z[np.sort(rng.choice(len(z),min(200000,len(z)),False))]; L,V,r,_=arrays(z); y=z['rate'].to_numpy(); o={}
    for k,s in dict(mid=100*L/V,up1=np.ceil(r-1e-9),up2=np.ceil(r/2-1e-9)*2,up5=np.ceil(r/5-1e-9)*5).items():
        b=lambda q: np.linalg.lstsq(np.c_[np.ones(len(y)),q,q>80,np.log(L)],y,rcond=None)[0]; b0,b1=b(r),b(s)
        o[k]=dict(mae=float(np.abs(s-r).mean()),wrong80=float(((s>80)!=(r>80)).mean()),lost80=float(((s<=80)&(r>80)).sum()/(r>80).sum()),b_ltv=[float(b0[1]),float(b1[1])],b_hi=[float(b0[2]),float(b1[2])])
    out[CAT[c]]=o
a=ama().filter((pl.col('ny')==Y)&(pl.col('mt')==0)).with_row_index('id'); h=X.with_row_index('hid').with_columns(pl.col('rate').round(3))
m=a.join(h.select('hid','tract','rate','term','purch','L','purpose','occ','cat'),on=['tract','rate','term'],how='inner',suffix='_h').filter(((pl.col('pu')==1)==(pl.col('purpose')==1))&((pl.col('occ')==1)==(pl.col('occ_h')==1))&(pl.col('purch')==9)); u=m.filter((pl.len().over('id')==1)&(pl.len().over('hid')==1)).with_columns((pl.col('A')-pl.col('L')).is_between(-5000,4999.99).alias('inb')); e=dict(n=len(u),in_bin=float(u['inb'].mean())); u=u.filter('inb')
for c in (0,1):
    w=u.filter(pl.col('cat')==c); P=post(*arrays(X[w['hid'].to_numpy()]),theta(Y,c)); A=w['A'].to_numpy(); hit=np.abs(P[:,0]-A)<.5; p=np.nan_to_num(P[:,1]); e[CAT[c]]=dict(n=len(w),exact=float(hit.mean()),acc90=float(hit[p>=.9].mean()))
out['no_ltv_key']=e; json.dump(out,open(f'{R}/results/mid_{Y}.json','w'),indent=1); print(Y,{k:{a:round(b,3) if not isinstance(b,list) else np.round(b,4).tolist() for a,b in v.items()} for k,v in out['conv_purchase'].items()},'REFI',{k:(round(v['mae'],2),round(v['wrong80'],3)) for k,v in out['conv_refi'].items()},e,flush=True)
