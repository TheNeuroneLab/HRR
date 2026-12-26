"""Frozen tests for one year. Usage: 03_confirm.py YEAR [threads]"""
import sys,json,time; from core import *
from fractions import Fraction
from scipy.stats import rankdata
Y=int(sys.argv[1]); nb.set_num_threads(int(sys.argv[2]) if len(sys.argv)>2 else 8); t0=time.time(); rng=np.random.default_rng(Y)
LIM=pl.read_csv(f'{R}/data/limits/limits.csv',schema_overrides={'county':pl.Utf8}).filter(pl.col('year')==Y); base=float(LIM['lim1'].min()); ENDS=dict(zip(range(2018,2026),(3100,4350,400,8250,7200,6200,6550,6500)))
full=load(Y).filter(pl.col('type')==1); res=dict(year=Y,n_conv=len(full),inbox=float(full['inbox'].mean()),base=base); full=full.filter(pl.col('inbox')); BINS=((0,.1),(.1,.3),(.3,.5),(.5,.7),(.7,.9),(.9,.97),(.97,1.01)); K8=lambda D,l: np.abs(np.rint(D*800/l)*l/800-D)<=.00501
ths={}
for c in (0,1):
    x=full.filter(pl.col('cat')==c); th=fit(*arrays(x[np.sort(rng.choice(len(x),30000,False))]),it=10); ths[c]=th; o=dict(n=len(x),om=th['om'],de=th['de'],decimals=np.bincount(x['d'].to_numpy(),minlength=7).tolist())
    D=np.nan_to_num(x['pts'].to_numpy()); L=x['L'].to_numpy(); T,C,Q=points_truth(L,D,8,1); has=(D>0)&(L>=1e5)
    g=x.with_columns(pl.Series('h',C>0)).filter(pl.Series(has)).group_by('lei').agg(pl.len().alias('n'),pl.col('h').mean()).filter((pl.col('n')>=50)&(pl.col('h')>.95)); o['menu_lenders']=len(g)
    ok=np.flatnonzero(x['lei'].is_in(g['lei'].to_list()).to_numpy()&(C==1)&(L>=1e5)); o['truth_n']=len(ok); ok=np.sort(rng.choice(ok,min(100000,len(ok)),False))
    O=post(*arrays(x[ok]),th); p=O[:,1]; tol=np.ceil(.5/Q[ok])+.5; e=np.abs(O[:,0]-T[ok]); hit=e<=tol
    kl=np.array([cls(b) for b in L[ok]-5000]); mode=np.array([np.argmax(th['pL'][k]-(.02/M)) for k in range(3)])[kl]+L[ok]-5000
    naive=np.clip(np.rint(x['r'].to_numpy()[ok]*x['V'].to_numpy()[ok]/100),L[ok]-5000,L[ok]+4999)
    o.update(exact=hit.mean(),post=p.mean(),mode=(np.abs(mode-T[ok])<=tol).mean(),midpoint=(np.abs(L[ok]-T[ok])<=tol).mean(),naive=(np.abs(naive-T[ok])<=tol).mean(),mae=e.mean(),mae_mid=np.abs(L[ok]-T[ok]).mean(),mae_naive=np.abs(naive-T[ok]).mean(),mae_pm=np.abs(O[:,7]-T[ok]).mean(),rmse_pm=np.sqrt(((O[:,7]-T[ok])**2).mean()),rmse_mid=np.sqrt(((L[ok]-T[ok])**2).mean()))
    o['calib']=[dict(lo=a,hi=b,n=int(q.sum()),post=float(p[q].mean()),acc=float(hit[q].mean())) for a,b in BINS for q in [(p>=a)&(p<b)] if q.sum()>=50]
    d_=x['d'].to_numpy()[ok]; r=x['r'].to_numpy()[ok]; o['by_d']={int(k):(int((d_==k).sum()),float(hit[d_==k].mean())) for k in np.unique(d_) if (d_==k).sum()>=100}
    den=np.array([Fraction(int(round(z*1e6)),10**8).limit_denominator(10**8).denominator for z in r]); o['by_den']=[(a,b,int(q.sum()),float(hit[q].mean())) for a,b in ((1,5),(6,20),(21,100),(101,1000),(1001,10000),(10001,10**8+1)) for q in [(den>=a)&(den<=b)] if q.sum()>=100]
    # random sample of all loans
    s=np.sort(rng.choice(len(x),min(400000,len(x)),False)); xs=x[s]; O=post(*arrays(xs),th); p=O[:,1]; o['sample']=dict(n=len(s),mean_post=p.mean(),ge50=(p>=.5).mean(),ge90=(p>=.9).mean(),ge97=(p>=.97).mean(),ent=O[:,6].mean(),sd=float(np.median(O[:,8])))
    q=has[s]; Ds=D[s][q]; lh=O[q,0]; ps=p[q]; f0=K8(Ds,lh); f1=np.mean([K8(Ds,lh+1000*k) for k in (-3,-2,-1,1,2,3)],0); o['h3']=[dict(lo=a,hi=b,n=int(m.sum()),fit=float(f0[m].mean()),placebo=float(f1[m].mean())) for a,b in BINS for m in [(ps>=a)&(ps<b)] if m.sum()>=50]
    np.savez_compressed(f'{R}/results/theta_{Y}_{c}.npz',pV=th['pV'],pL=th['pL'],phi=th['phi'],f=th['f']); res[CAT[c]]=o; print(Y,CAT[c],'exact %.3f mode %.3f'%(o['exact'],o['mode']),round(time.time()-t0),flush=True)
# limit bin
lb=np.floor(base/M)*M; cb=LIM.filter(pl.col('lim1')==base)['county'].to_list(); z=full.filter((pl.col('L')==lb+5000)&(pl.col('units')==1)&pl.col('county').is_in(cb)&pl.col('clf').is_in(['C','NC'])); LB={}
Ps=[];Fl=[];Eq={y:0. for y in ENDS}; 
for c in (0,1):
    u=z.filter(pl.col('cat')==c)
    O=post(*arrays(u),ths[c],np.full(len(u),base)); Ps.append(O[:,9]); Fl.append((u['clf']=='C').to_numpy())
    for y,e in ENDS.items(): Eq[y]+=O[:,10].sum() if y==Y else post(*arrays(u),ths[c],np.full(len(u),lb+e))[:,10].sum()
P=np.concatenate(Ps); F=np.concatenate(Fl); rk=rankdata(P); n1=F.sum(); n0=len(F)-n1; res['limit_bin']=dict(n=len(F),flag_C=F.mean(),post_C=P.mean(),auc=(rk[F].sum()-n1*(n1+1)/2)/(n1*n0) if n1*n0 else None,acc=((P>.5)==F).mean(),brier=((P-F)**2).mean(),eq_share={y:v/len(F) for y,v in Eq.items()})
json.dump(res,open(f'{R}/results/confirm_{Y}.json','w'),indent=1,default=float); print(Y,'done',res['limit_bin'],round(time.time()-t0),'s',flush=True)
