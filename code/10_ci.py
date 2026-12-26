"""Lender-clustered intervals, equal-lender averages, loan-size split. Usage: 10_ci.py YEAR threads"""
import sys,json; from core import *
Y=int(sys.argv[1]); nb.set_num_threads(int(sys.argv[2])); rng=np.random.default_rng(Y+11); out={}
full=load(Y).filter((pl.col('type')==1)&pl.col('inbox')&(pl.col('pts')>0)&(pl.col('L')>=1e5))
for c in (0,1):
    x=full.filter(pl.col('cat')==c); T,C,Q=points_truth(x['L'].to_numpy(),x['pts'].to_numpy(),8,1)
    g=x.with_columns(pl.Series('h',C>0)).group_by('lei').agg(pl.len().alias('n'),pl.col('h').mean()).filter((pl.col('n')>=50)&(pl.col('h')>.95)); ok=np.flatnonzero(x['lei'].is_in(g['lei'].to_list()).to_numpy()&(C==1)); ok=np.sort(rng.choice(ok,min(50000,len(ok)),False)); u=x[ok]
    O=post(*arrays(u),theta(Y,c)); hit=np.abs(O[:,0]-T[ok])<=np.ceil(.5/Q[ok])+.5; code=u['lei'].cast(pl.Categorical).to_physical().to_numpy(); _,code=np.unique(code,return_inverse=True); G=code.max()+1; n=np.bincount(code,minlength=G); s=np.bincount(code,weights=hit,minlength=G); top=O[:,1]>=.9; nt=np.bincount(code,weights=top,minlength=G); st=np.bincount(code,weights=top&hit,minlength=G)
    B=rng.integers(0,G,(2000,G)); b=s[B].sum(1)/n[B].sum(1); bt=st[B].sum(1)/np.maximum(nt[B].sum(1),1); z=n>=30; a=s[z]/n[z]; L=u['L'].to_numpy()
    out[CAT[c]]=dict(n=len(ok),lenders=int(G),exact=float(hit.mean()),ci=np.percentile(b,[2.5,97.5]).tolist(),acc90=float(hit[top].mean()),share90=float(top.mean()),ci90=np.percentile(bt,[2.5,97.5]).tolist(),lender_mean=float(a.mean()),lender_q=np.percentile(a,[10,50,90]).tolist(),largest=float(n.max()/n.sum()),by_size=[(lo,hi,int(m.sum()),float(hit[m].mean())) for lo,hi in ((1e5,2e5),(2e5,3e5),(3e5,4e5),(4e5,6e5),(6e5,1e6),(1e6,1e7)) for m in [(L>=lo)&(L<hi)] if m.sum()>=100])
    print(Y,CAT[c],{k:(np.round(v,3).tolist() if k!='by_size' else [round(q[3],2) for q in v]) for k,v in out[CAT[c]].items()},flush=True)
json.dump(out,open(f'{R}/results/ci_{Y}.json','w'),indent=1)
