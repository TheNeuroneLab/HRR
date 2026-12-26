"""Does the five-field repair keep the file useful? Published HMDA analyses run on the original and the repaired file. Usage: 62_useful.py YEAR threads
rate gaps by race and ethnicity (after Bartlett et al. 2022), the same with points and credits (after Bhutta and Hizmo 2021), denial gaps, points paid, bunching at 80%. Lender and county x purpose effects; errors clustered by lender."""
import sys,json,time,os; os.environ['POLARS_MAX_THREADS']=sys.argv[2]
import numpy as np,polars as pl,numba as nb
Y=int(sys.argv[1]); nb.set_num_threads(int(sys.argv[2])); R=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); rng=np.random.default_rng(Y+62); t0=time.time(); NMAX=1_000_000
d=pl.read_parquet(f'{R}/data/util/{Y}.parquet').filter((pl.col('term')==360)&(pl.col('occ')==1)&(pl.col('units')==1)&~pl.col('odd')&pl.col('purpose').is_in([1,31,32])&pl.col('r').is_between(20,100)&pl.col('L').is_between(30000,3000000)&pl.col('V').is_between(30000,10000000)&pl.col('inc').is_between(10,2000)&~pl.col('dti').is_in(['Exempt','NA','','>60%'])&(pl.col('race')!='Race Not Available')&(pl.col('eth')!='Ethnicity Not Available')&(pl.col('county').str.len_chars()==5))
out=dict(year=Y,rows=len(d))
def design(x,rep):
    r=x['r'].to_numpy(); r=np.ceil(r-1e-9) if rep else r; c100=lambda v: np.floor(v/100+.5)*100 if rep else v
    L=x['L'].to_numpy().astype(float); P=100*c100(np.nan_to_num(x['pts'].to_numpy()))/L; C=100*c100(np.nan_to_num(x['cred'].to_numpy()))/L; F=100*c100(np.nan_to_num(x['costs'].to_numpy()))/L
    return r,np.clip(P,0,8),np.clip(C,0,8),np.clip(F,0,12)
def controls(x,r,lin):
    b=[(r>a)&(r<=e) for a,e in ((50,60),(60,70),(70,75),(75,80),(80,85),(85,90),(90,95),(95,100))]; ref=x['purpose'].to_numpy()
    c=[r] if lin else [z.astype(float) for z in b]+[(z&(ref!=1)).astype(float) for z in b]
    for k in sorted(set(x['dti'].to_list()))[1:]: c.append((x['dti']==k).to_numpy().astype(float))
    for k in ('25-34','35-44','45-54','55-64','65-74','>74'): c.append((x['age']==k).to_numpy().astype(float))
    c+=[np.log(x['inc'].to_numpy().astype(float)),np.log(x['L'].to_numpy().astype(float)),(ref==32).astype(float)]; return c
RACE=[('Black',lambda x:(x['race']=='Black or African American').to_numpy()),('Hispanic',lambda x:(x['eth']=='Hispanic or Latino').to_numpy()),('Asian',lambda x:(x['race']=='Asian').to_numpy())]
@nb.njit(parallel=True)
def demean(X,g1,G1,g2,G2,it):
    n,k=X.shape; n1=np.bincount(g1,minlength=G1); n2=np.bincount(g2,minlength=G2)
    for j in nb.prange(k):
        for _ in range(it):
            for g,G,m in ((g1,G1,n1),(g2,G2,n2)):
                s=np.zeros(G)
                for i in range(n): s[g[i]]+=X[i,j]
                for q in range(G): s[q]/=max(m[q],1)
                for i in range(n): X[i,j]-=s[g[i]]
def ols(y,cols,x,keep):
    lid=np.unique(x['lei'].to_numpy(),return_inverse=True)[1]; cid=np.unique((x['county']+(x['purpose']==1).cast(pl.Utf8)).to_numpy(),return_inverse=True)[1]; X=np.asfortranarray(np.c_[y,np.column_stack(cols)]); demean(X,lid,lid.max()+1,cid,cid.max()+1,12); y=X[:,0]; Z=X[:,1:]; A=np.linalg.pinv(Z.T@Z); b=A@(Z.T@y); e=y-Z@b
    S=np.column_stack([np.bincount(lid,Z[:,j]*e) for j in range(Z.shape[1])]); V=A@(S.T@S)@A; G=lid.max()+1; se=np.sqrt(np.diag(V)*G/(G-1)); return b[:keep],se[:keep],1-(e@e)/(y@y)
def both(name,x,yf,xf,names,scale):
    o={}
    for nm,rep in (('original',False),('repaired',True)):
        ds=design(x,rep); b,se,r2=ols(yf(x,ds),xf(x,ds),x,len(names)); o[nm]=dict(b=(b*scale).tolist(),se=(se*scale).tolist(),r2=float(r2))
    o['names']=names; o['n']=len(x); o['lenders']=int(x['lei'].n_unique()); a,b=np.array(o['original']['b']),np.array(o['repaired']['b']); o['shift_se']=(np.abs(a-b)/np.array(o['original']['se'])).tolist(); out[name]=o
    print(Y,name,len(x),[(n,round(p,3),round(q,3),'se',round(s,3),'shift/se',round(z,3)) for n,p,q,s,z in zip(names,a,b,o['original']['se'],o['shift_se'])],round(time.time()-t0),'s',flush=True)
rf=[n for n,_ in RACE]; race=lambda x:[f(x).astype(float) for _,f in RACE]
o1=d.filter((pl.col('act')==1)&pl.col('rate').is_between(.5,15)); 
if len(o1)>NMAX: o1=o1.sample(NMAX,seed=Y)
rate=lambda x,ds: x['rate'].to_numpy().astype(float)
both('rate_gap',o1,rate,lambda x,ds: race(x)+controls(x,ds[0],False),rf,100)
both('rate_gap_linear',o1,rate,lambda x,ds: race(x)+[ds[0]]+controls(x,ds[0],True)[1:],rf+['ratio, per point'],100)
both('rate_gap_points',o1,rate,lambda x,ds: race(x)+[ds[1],ds[2]]+controls(x,ds[0],False),rf+['points, per 1%','credits, per 1%'],100)
both('points_gap',o1,lambda x,ds: ds[1]-ds[2],lambda x,ds: race(x)+controls(x,ds[0],False),rf,100)
both('cost_gap',o1.filter(pl.col('costs').is_not_null()),lambda x,ds: ds[3],lambda x,ds: race(x)+controls(x,ds[0],False),rf,100)
del o1; d2=d if len(d)<=NMAX else d.sample(NMAX,seed=Y+1)
both('denial_gap',d2,lambda x,ds:(x['act']==3).to_numpy().astype(float),lambda x,ds: race(x)+controls(x,ds[0],False),rf,100)
# bunching: observed over smooth count at the ratio's thresholds (purchases, originated), whole-point bins (k-1,k]
r=d.filter((pl.col('act')==1)&(pl.col('purpose')==1))['r'].to_numpy(); bn={}
for nm,q in (('original',r),('repaired',np.ceil(r-1e-9))):
    k=np.ceil(q-1e-9).astype(int); h=np.bincount(k,minlength=101)[40:101].astype(float); x=np.arange(40,101); T=(60,70,75,80,85,90,95,97); m=~np.isin(x,T); p=np.polyfit((x[m]-70)/30,np.log(np.maximum(h[m],1)),5); s=np.exp(np.polyval(p,(x-70)/30)); bn[nm]={str(t):float(h[t-40]/s[t-40]) for t in T}
bn['exactly80']=float((np.abs(r-80)<1e-9).mean()); bn['in79_80']=float(((r>79)&(r<=80)).mean()); out['bunching']=bn; print(Y,'bunching',bn)
json.dump(out,open(f'{R}/results/useful_{Y}.json','w'),indent=1); print(round(time.time()-t0),'s')
