"""Stage 2: one attacker for every publication format (ratio rule or noise, points rule)."""
from core import *
import importlib
def ama(): return importlib.import_module('30_ama_match').ama()
def sample(Y):
    """conventional sample with lender menu share s"""
    x=load(Y).filter((pl.col('type')==1)&pl.col('inbox')); D=np.nan_to_num(x['pts'].to_numpy()); L=x['L'].to_numpy(); C=points_truth(L,D,8,1)[1]; h=C>0; h0=np.mean([points_truth(L+k,D,8,1)[1]>0 for k in (-20000,20000)],0); has=D>0
    g=x.select('lei').with_columns(pl.Series('h',h.astype(float)),pl.Series('h0',np.asarray(h0,float))).filter(pl.Series(has)).group_by('lei').agg(pl.len().alias('m'),pl.col('h').mean(),pl.col('h0').mean())
    g=g.with_columns((((pl.col('h')-pl.col('h0'))/(1-pl.col('h0').clip(0,.95))).clip(0,1)*pl.col('m')/(pl.col('m')+10)+.3*10/(pl.col('m')+10)).clip(.01,.995).alias('s'))
    x=x.join(g.select('lei','s'),on='lei',how='left',maintain_order='left').with_columns(pl.col('s').fill_null(.3))
    return x
def certified(x,dec3=False):
    """indices and amounts certified by the fees of menu lenders (same rule as stage 1)"""
    D=np.nan_to_num(x['pts'].to_numpy()); L=x['L'].to_numpy(); T,C,Q=points_truth(L,D,8,1); has=(D>0)&(L>=1e5)
    g=x.with_columns(pl.Series('h',C>0)).filter(pl.Series(has)).group_by('lei').agg(pl.len().alias('n'),pl.col('h').mean()).filter((pl.col('n')>=50)&(pl.col('h')>.95))
    ok=x['lei'].is_in(g['lei'].to_list()).to_numpy()&(C==1)&(L>=1e5)
    if dec3: ok&=(x['d'].to_numpy()==3)
    ok=np.flatnonzero(ok); return ok,T[ok],np.ceil(.5/Q[ok])+.5
def tabs(th):
    tg=np.flatnonzero(th['phi']>1e-5)/1000.; return tg,th['phi'][np.rint(tg*1000).astype(int)]
@nb.njit(parallel=True)
def attack(L,V,r,hs,ws,tg,tw,D,hD,s,At,pV,pL,phi,f,om,de,qmin):
    """r published ratio; published value = exact + error, error density = sum_c ws[c] on |e|<=hs[i,c]; tg sorted exact targets, tw weights.
    D published points (0 = none), hD its half width; At: amount queried (0 = none). Returns Lhat, posterior, P(At), entropy, background share."""
    n=len(L); K=hs.shape[1]; O=np.zeros((n,5))
    for i in nb.prange(n):
        lb=L[i]-5000; vb=V[i]-5000; kv=cls(vb); kl=cls(lb); il=int(lb); jf=int(min(max(r[i],0),111)); sc=f[jf]*100*M/V[i]*(1-om-de); W=np.zeros(M+1); A=np.zeros(M); B=0.
        rg=100*(M/V[i])*(1+L[i]/V[i])
        for c in range(K):
            B+=ws[c]*de*f[jf]*100*M/V[i]*min(1.,2*hs[i,c]/rg)
        for v in range(M):
            q=pV[kv,v]
            if q<qmin: continue
            for c in range(K):
                a,b=window(vb+v,r[i],hs[i,c],lb)
                if b>=a: W[a-il]+=q*sc*ws[c]; W[b-il+1]-=q*sc*ws[c]
        for c in range(K):
            j=np.searchsorted(tg,r[i]-hs[i,c]-1e-7)
            while j<len(tg) and tg[j]<=r[i]+hs[i,c]+1e-7:
                for v in range(M):
                    q=pV[kv,v]
                    if q<qmin: continue
                    x=int(np.floor(tg[j]*(vb+v)/100+1e-6))-il
                    if x>=0 and x<M: A[x]+=q*om*tw[j]*ws[c]
                j+=1
        t=0.
        for l in range(M):
            t+=W[l]
            if t>1e-14*sc: A[l]+=t*pL[kl,l]
        if D[i]>0:
            on=s[i]/40.; S=0.
            for l in range(M):
                a=np.ceil((D[i]-hD-.0001)*800/(lb+l)); b=np.floor((D[i]+hD+.0001)*800/(lb+l)); k=max(0.,b-max(a,1.)+1)
                y=min(1.,(1-s[i])*2*hD/(.05*L[i]))+on*k; A[l]*=y; S+=y
            B*=S/M
        Z=A.sum(); T=Z+B
        if not Z>0: O[i,0]=np.nan; O[i,2]=1./M; O[i,4]=1.; continue
        m=np.argmax(A); O[i,0]=lb+m; O[i,1]=A[m]/T; O[i,4]=B/T
        if At[i]>0:
            x=int(At[i]-lb)
            if x>=0 and x<M: O[i,2]=(A[x]+B/M)/T
        e=0.
        for l in range(M):
            if A[l]>0: e-=A[l]/Z*np.log2(A[l]/Z)
        O[i,3]=e
    return O
def go(L,V,r,h,th,D=None,hD=.005,s=None,At=None,ws=None,tg=None,tw=None,qmin=0.):
    """h: scalar, vector or (n,K) half widths. ws scales each component (rounding: 1)."""
    n=len(L); h=np.asarray(h,float); h=np.full((n,1),float(h)) if h.ndim==0 else (h[:,None] if h.ndim==1 else h); ws=np.ones(h.shape[1]) if ws is None else np.asarray(ws,float)
    if tg is None: tg,tw=tabs(th)
    z=np.zeros(n); return attack(L,V,r,h,ws,tg,tw,z if D is None else np.nan_to_num(D),hD,z+.3 if s is None else s,z if At is None else At,th['pV'],th['pL'],th['phi'],th['f'],th['om'],th['de'],qmin)
def half(d): return .5*10.0**(-d.astype(float))
