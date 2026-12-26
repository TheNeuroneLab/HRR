"""Second loans. (a) first liens for which the file also holds a second-lien record of the same home (same tract, year, value bin, income, combined ratio); (b) FHLBank loans matched without the ratio, by the gap between the published combined ratio and the ratio of the first loan. Usage: 53_secondlien.py YEAR threads"""
import sys,json; from lib7 import *
Y=int(sys.argv[1]); nb.set_num_threads(int(sys.argv[2])); X=sample(Y).with_row_index('xi'); out=dict(year=Y)
s=pl.read_parquet(f'{R}/data/parquet/{Y}.parquet',columns=['tract','V','inc','r','lien','occ','L']).filter((pl.col('lien')==2)&pl.col('inc').is_not_null()&pl.col('r').is_not_null()&pl.col('V').is_not_null()).select('tract','V','inc','r',pl.col('L').alias('L2'))
f=X.select('xi','tract','V','inc','r').join(s.unique(['tract','V','inc','r']),on=['tract','V','inc','r'],how='inner')['xi'].unique().to_numpy(); fl=np.zeros(len(X),bool); fl[f]=True
allf=pl.read_parquet(f'{R}/data/parquet/{Y}.parquet',columns=['tract','V','inc','r','lien','type']).filter((pl.col('lien')==1)&(pl.col('type')==1)&pl.col('inc').is_not_null()).join(s.unique(['tract','V','inc','r']),on=['tract','V','inc','r'],how='semi')
out['flag_all_first']=len(allf); out['flag_in_sample']=int(fl.sum()); out['n']=len(X)
TH=[theta(Y,c) for c in (0,1)]; cat=X['cat'].to_numpy()
ok,T,tol=certified(X)
for c in (0,1):
    o={}; w=np.flatnonzero(fl&(cat==c)); rng=np.random.default_rng(Y)
    if len(w)>30000: w=np.sort(rng.choice(w,30000,False))
    P=post(*arrays(X[w]),TH[c]); o['flag_share']=float(fl[cat==c].mean()); o['flag_ge90']=float((np.nan_to_num(P[:,1])>=.9).mean())
    k=np.flatnonzero(cat[ok]==c); g=fl[ok[k]]
    for nm,z in (('flag',k[g]),('other',k[~g])):
        z=z if len(z)<=30000 else np.sort(rng.choice(z,30000,False)); P=post(*arrays(X[ok[z]]),TH[c]); p=np.nan_to_num(P[:,1]); h=np.abs(P[:,0]-T[z])<=tol[z]; b=p>=.9
        e=dict(n=len(z),exact=float(h.mean()),ge90=float(b.mean()),n90=int(b.sum()),acc90=float(h[b].mean()) if b.sum() else None)
        x=X[ok[z]]; D=np.nan_to_num(x['pts'].to_numpy()); o['cert_'+nm]=e
    out[CAT[c]]=o
# FHLBank, amount and ratio not used as keys: HMDA ratio against the first-loan ratio of the other agency
a=ama().filter((pl.col('ny')==Y)&(pl.col('mt')==0)).with_row_index('id'); h=X.with_columns(pl.col('rate').round(3))
m=a.join(h.select('xi','tract','rate','term','purch','L','V','r','occ','cat'),on=['tract','rate','term'],how='inner',suffix='_h').filter(((pl.col('pu')==1)==(pl.col('cat')==0))&((pl.col('occ')==1)==(pl.col('occ_h')==1))&(pl.col('purch')==9)); u=m.filter((pl.len().over('id')==1)&(pl.len().over('xi')==1)).filter((pl.col('A')-pl.col('L')).is_between(-5000,4999.99)).with_columns((pl.col('r')-pl.col('ltv')).alias('gap'))
out['fhlb_n']=len(u); xi=u['xi'].to_numpy(); A=u['A'].to_numpy(); gap=u['gap'].to_numpy(); r=u['r'].to_numpy(); V=u['V'].to_numpy(); L0=np.zeros(len(u)); p=np.zeros(len(u)); cu=u['cat'].to_numpy()
for c in (0,1):
    w=np.flatnonzero(cu==c); P=post(*arrays(X[xi[w]]),TH[c]); L0[w]=np.nan_to_num(P[:,0]); p[w]=np.nan_to_num(P[:,1])
hit=np.abs(L0-A)<.5; b=p>=.9; g=np.zeros(len(u),bool); g[:]=fl[xi]; f_=lambda z: dict(n=int(z.sum()),exact=float(hit[z].mean()) if z.any() else None,ge90=float(b[z].mean()) if z.any() else None,n90=int((z&b).sum()),acc90=float(hit[z&b].mean()) if (z&b).any() else None)
out['fhlb']={'close':f_(np.abs(gap)<=1),'above1':f_(gap>1),'below1':f_(gap<-1),'flag':f_(g),'noflag':f_(~g),'all':f_(np.ones(len(u),bool))}
json.dump(out,open(f'{R}/results/sl_{Y}.json','w'),indent=1); print(json.dumps(out),flush=True)
