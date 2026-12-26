"""Aggregate disclosure exposure in a random sample of tracts. No linkage to any other source; only shares are kept. Usage: 07_unique.py YEAR threads"""
import sys,json,time; from core import *
Y=int(sys.argv[1]); nb.set_num_threads(int(sys.argv[2])); rng=np.random.default_rng(Y+9); t0=time.time()
allr=pl.read_parquet(f'{R}/data/parquet/{Y}.parquet').filter((pl.col('lien')==1)&(pl.col('tract').str.len_chars()==11)); tr=allr['tract'].unique().sort(); pick=tr.gather(np.sort(rng.choice(len(tr),4000,False)).tolist())
cell=allr.filter(pl.col('tract').is_in(pick.to_list())).group_by('tract','L').len().rename({'len':'cell'})
x=load(Y).filter((pl.col('type')==1)&pl.col('inbox')&pl.col('tract').is_in(pick.to_list())).join(cell,on=['tract','L'],how='left',maintain_order='left')
Lh=np.zeros(len(x)); p=np.zeros(len(x))
for c in (0,1):
    k=np.flatnonzero((x['cat']==c).to_numpy()); O=post(*arrays(x[k]),theta(Y,c)); Lh[k]=np.nan_to_num(O[:,0]); p[k]=np.nan_to_num(O[:,1])
x=x.with_columns(pl.Series('Lh',Lh),pl.Series('p',p),pl.Series('sure',p>=.9)); w=x.group_by('tract','L').agg(pl.len().alias('conv'),(pl.col('sure')).sum().alias('ns')); x=x.join(w,on=['tract','L'],how='left',maintain_order='left'); v=x.group_by('tract','Lh').agg(pl.col('sure').sum().alias('same')); x=x.join(v,on=['tract','Lh'],how='left',maintain_order='left')
cellv=x['cell'].to_numpy(); sure=x['sure'].to_numpy(); allsure=(x['ns']==x['cell']).to_numpy(); u0=cellv==1; u1=sure&(u0|(allsure&(x['same']==1).to_numpy()))
o=dict(year=Y,tracts=4000,loans=len(x),alone_in_bin=float(u0.mean()),exact90=float(sure.mean()),alone_and_exact90=float((u0&sure).mean()),singled_out_exact=float(u1.mean()),cell_mean=float(cellv.mean()),shared=float((~u0).mean()),shared_exact90=float(sure[~u0].mean()))
json.dump(o,open(f'{R}/results/unique_{Y}.json','w'),indent=1); print(o,round(time.time()-t0),'s',flush=True)
