"""Check of the counting law: impostor pairs on a (g,h) lattice inside the two bins, against delta*V*W/(g*h); exact Bayes accuracy; real certified loans by predicted count."""
import json,time; from core import *
nb.set_num_threads(3); t0=time.time()
@nb.njit(parallel=True)
def mc(n,Vlo,Vhi,g,h,dec,seed):
    c=np.zeros(n); lam=np.zeros(n)
    for i in nb.prange(n):
        np.random.seed(seed+i); V=np.random.randint(int(Vlo/g),int(Vhi/g))*g; rho=np.random.uniform(.3,.97); L=np.floor(rho*V/h)*h
        if L<30000: c[i]=np.nan; continue
        r=np.round(100*L/V*10**dec)/10**dec; hw=.5*10.0**(-dec); vb=np.floor(V/M)*M; lb=np.floor(L/M)*M; k=0; v=np.ceil(vb/g)*g
        while v<vb+M:
            a=max(np.ceil((r-hw)*v/100/h-1e-9)*h,np.ceil(lb/h)*h); b=min(np.floor((r+hw)*v/100/h+1e-9)*h,lb+M-1)
            if b>=a: k+=int(round((np.floor(b/h)*h-a)/h))+1
            v+=g
        c[i]=k-1
        # area of the feasible region inside the two bins / (g h)
        m=400; ar=0.
        for q in range(m):
            v=vb+(q+.5)*M/m; ar+=max(0.,min((r+hw)*v/100,lb+M)-max((r-hw)*v/100,lb))*M/m
        lam[i]=ar/(g*h)
    return c,lam
rows=[]
for g,h in ((1000,1000),(1000,100),(1000,50),(100,100),(100,50),(100,1),(1,1)):
    for dec in (0,1,2,3,4,5):
        c,l=mc(4000,150000,900000,g,h,dec,1); k=np.isfinite(c); V=400000; rows.append(dict(g=g,h=h,dec=dec,impostors=float(c[k].mean()),area=float(l[k].mean()),acc=float((1/(1+c[k])).mean()),law=float(10.0**(-dec)/100*525000*M/(g*h))))
for q in rows:
    if (q['g'],q['h']) in ((1000,50),(100,1)): print({k:round(v,4) for k,v in q.items()})
# real loans: accuracy by predicted number of impostors on the (1000,50) lattice, ratios with denominators above 100 only
real=[]
from fractions import Fraction
for Y in (2022,2024):
  for c in (0,1):
    x=load(Y).filter((pl.col('type')==1)&pl.col('inbox')&(pl.col('cat')==c)); D=np.nan_to_num(x['pts'].to_numpy()); L=x['L'].to_numpy(); T,C,Q=points_truth(L,D,8,1); has=(D>0)&(L>=1e5)
    g=x.with_columns(pl.Series('h',C>0)).filter(pl.Series(has)).group_by('lei').agg(pl.len().alias('n'),pl.col('h').mean()).filter((pl.col('n')>=50)&(pl.col('h')>.95)); ok=np.flatnonzero(x['lei'].is_in(g['lei'].to_list()).to_numpy()&(C==1)&(L>=1e5)&(x['rd'].to_numpy()>=2)&(x['rd'].to_numpy()<=3)); ok=np.sort(np.random.default_rng(0).choice(ok,min(30000,len(ok)),False)); y=x[ok]
    O=post(*arrays(y),theta(Y,c)); hit=np.abs(O[:,0]-T[ok])<=np.ceil(.5/Q[ok])+.5; lam=10.0**(-y['d'].to_numpy().astype(float))/100*y['V'].to_numpy()*M/5e4
    real.append((c,lam,hit,O[:,1]))
res=dict(mc=rows,real={})
for c in (0,1):
    lam,hit,p=[np.concatenate([q[k] for q in real if q[0]==c]) for k in (1,2,3)]; e=[0,.25,.35,.5,.7,1,1.5,2.5,4,6,9,14,30]; res['real'][CAT[c]]=[dict(lam=float(np.exp(np.log(lam[m]).mean())),n=int(m.sum()),acc=float(hit[m].mean()),post=float(p[m].mean())) for a,b in zip(e[:-1],e[1:]) for m in [(lam>=a)&(lam<b)] if m.sum()>=100]; print(CAT[c],[(round(q['lam'],2),q['n'],round(q['acc'],3)) for q in res['real'][CAT[c]]])
json.dump(res,open(f'{R}/results/theory.json','w'),indent=1); print(round(time.time()-t0),'s')
