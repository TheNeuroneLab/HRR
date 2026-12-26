"""Arithmetic recovery of binned mortgage amounts. Blind: never reads points, fees or the conforming flag."""
import numpy as np, numba as nb, polars as pl, os
R=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); M=10000
CAT=['conv_purchase','conv_refi','va','fha_usda']
def load(Y,extra=None):
    d=pl.read_parquet(f'{R}/data/parquet/{Y}.parquet').filter((pl.col('lien')==1)&(pl.col('r')>5)&(pl.col('r')<110)&(pl.col('V')>=25000)&(pl.col('V')<1e7)&(pl.col('L')>=25000)&(pl.col('biz')!=1))
    d=d.with_columns(pl.when(pl.col('type')==3).then(2).when(pl.col('type')!=1).then(3).when(pl.col('purpose')==1).then(0).otherwise(1).alias('cat'))
    g=d.group_by('lei').agg(pl.len().alias('ln'),(pl.col('rd')==3).mean().alias('d3'),(pl.col('rd')==2).mean().alias('d2'),(pl.col('rd')==1).mean().alias('d1'),(pl.col('rd')>=4).mean().alias('d4'))
    g=g.with_columns(pl.when(pl.col('ln')<30).then(pl.when(pl.col('d3')>0).then(3).otherwise(2)).when(pl.col('d4')>.5).then(4).when(pl.col('d3')>.05).then(3).when(pl.col('d2')>.05).then(2).when(pl.col('d1')>.05).then(1).otherwise(0).alias('dl')).select('lei','dl','ln')
    d=d.join(g,on='lei',how='left',maintain_order='left').with_columns(pl.max_horizontal('rd','dl').clip(0,6).alias('d'))
    lo,hi=pl.col('L')-5000,pl.col('L')+5000; vl,vh=pl.col('V')-5000,pl.col('V')+5000
    return d.with_columns(((pl.col('r')>=100*lo/vh-.001)&(pl.col('r')<=100*hi/vl+.001)).alias('inbox'))
def arrays(d): return [d[c].to_numpy().astype(np.float64) for c in ('L','V','r')]+[d['d'].to_numpy().astype(np.int64)]
@nb.njit
def cls(b):  # leading-digit class of a bin: 100k multiple, 50k multiple, other
    k=int(b//M)%10
    return 0 if k==0 else (1 if k==5 else 2)
@nb.njit
def window(v,r,h,lb):
    a=int(np.ceil((r-h)*v/100-1e-6)); b=int(np.floor((r+h)*v/100+1e-6))   # inclusive integer amounts consistent with r
    a=max(a,int(lb)); b=min(b,int(lb)+M-1)
    return a,b
@nb.njit(parallel=True)
def estep(L,V,r,d,pV,pL,cL,phi,f,om,de):
    n=len(L); nt=nb.get_num_threads()
    aV=np.zeros((nt,3,M)); aD=np.zeros((nt,3,M+1)); aR=np.zeros((nt,3,M)); aphi=np.zeros((nt,len(phi))); af=np.zeros((nt,len(f))); s=np.zeros((nt,4,8))
    for t in nb.prange(nt):
        wa=np.zeros(M); wr=np.zeros(M)
        for i in range(t*n//nt,(t+1)*n//nt):
            lb=L[i]-5000; vb=V[i]-5000; h=.5*10.0**(-d[i]); kv=cls(vb); kl=cls(lb); ir=int(round(r[i]*1000)); jf=int(r[i])
            sc=f[jf]*100*M/V[i]*(1-om-de); ph=om*phi[ir]; Z=0.;ZR=0.
            for v in range(M):
                wa[v]=0.;wr[v]=0.
                q=pV[kv,v]
                if q<1e-9: continue
                a,b=window(vb+v,r[i],h,lb)
                if b>=a: wa[v]=q*sc*(cL[kl,b-int(lb)+1]-cL[kl,a-int(lb)])
                if ph>0:
                    x=np.floor(r[i]*(vb+v)/100+1e-6)
                    if x>=lb and x<lb+M: wr[v]=q*ph
                Z+=wa[v]; ZR+=wr[v]
            rg=100*(M/V[i])*(1+L[i]/V[i]); B=de*f[jf]*100*M/V[i]*min(1.,2*h/rg); T=Z+ZR+B
            if not T>0: s[t,3,0]+=1; continue
            s[t,0,0]+=np.log(T); s[t,1,0]+=ZR/T; s[t,2,0]+=B/T; aphi[t,ir]+=ZR/T; af[t,jf]+=1-ZR/T
            for v in range(M):
                w=(wa[v]+wr[v])/T
                if w<=0: continue
                aV[t,kv,v]+=w
                if wa[v]>0:
                    a,b=window(vb+v,r[i],h,lb); g=wa[v]/T/(cL[kl,b-int(lb)+1]-cL[kl,a-int(lb)])
                    aD[t,kl,a-int(lb)]+=g; aD[t,kl,b-int(lb)+1]-=g
    return aV.sum(0),aD.sum(0),aphi.sum(0),af.sum(0),s.sum(0)
def fit(L,V,r,d,it=25,eps=.02,verbose=False,om0=.3):
    n=len(L); g0=np.full((3,M),1./M); 
    base=np.full(M,.1/M); base[::1000]+=.4/10; base[::100]+=.3/100; base[::10]+=.2/1000
    pV=np.tile(base/base.sum(),(3,1)); pL=pV.copy(); phi=np.bincount(np.rint(r*1000).astype(int),minlength=111001).astype(float); phi=np.maximum(phi-5,0); phi/=max(phi.sum(),1)
    f=np.bincount(r.astype(int),minlength=112)+1.; f/=f.sum(); om,de=om0,.1; ll=[]
    for k in range(it):
        cL=np.zeros((3,M+1)); cL[:,1:]=np.cumsum(pL,1)
        aV,aD,ap,af,s=estep(L,V,r,d,pV,pL,cL,phi,f,om,de); ll.append(s[0,0]/n)
        aL=np.maximum(np.cumsum(aD,1)[:,:M],0)*pL
        def upd(a):
            t=a.sum(1,keepdims=True)+1e-12; pool=a.sum(0)/a.sum(); u=(a+200*pool)/(t+200)          # shrink digit classes to the pooled histogram
            return (1-eps)*u+eps*g0
        pV,pL=upd(aV),upd(aL)
        phi=np.maximum(ap-5,0); phi/=max(phi.sum(),1e-12); f=af+1; f/=f.sum(); om=s[1,0]/n; de=max(s[2,0]/n,1e-3)
        if k>4 and ll[-1]-ll[-2]<2e-5: break
    if verbose: print('it',k+1,'ll %.4f om %.3f de %.3f'%(ll[-1],om,de))
    return dict(pV=pV,pL=pL,phi=phi,f=f,om=om,de=de,ll=ll)
@nb.njit(parallel=True)
def _post(L,V,r,d,lim,pV,pL,cL,phi,f,om,de):
    n=len(L); O=np.zeros((n,11))
    nt=nb.get_num_threads()
    for t in nb.prange(nt):
        A=np.zeros(M); U=np.zeros(M); W=np.zeros(M+1)
        for i in range(t*n//nt,(t+1)*n//nt):
            lb=L[i]-5000; vb=V[i]-5000; h=.5*10.0**(-d[i]); kv=cls(vb); kl=cls(lb); ir=int(round(r[i]*1000)); jf=int(r[i]); il=int(lb)
            sc=f[jf]*100*M/V[i]*(1-om-de); ph=om*phi[ir]; Z=0.; ZR=0.; A[:]=0.; U[:]=0.; W[:]=0.
            for v in range(M):
                q=pV[kv,v]; a,b=window(vb+v,r[i],h,lb)
                if b>=a:
                    w=q*sc*(cL[kl,b-il+1]-cL[kl,a-il]); Z+=w; U[v]+=w
                    W[a-il]+=q*sc; W[b-il+1]-=q*sc
                if ph>0:
                    x=int(np.floor(r[i]*(vb+v)/100+1e-6))-il
                    if x>=0 and x<M: ZR+=q*ph; U[v]+=q*ph; A[x]+=q*ph
            cw=0.
            for l in range(M):
                cw+=W[l]
                if cw>1e-14*sc: A[l]+=cw*pL[kl,l]
            rg=100*(M/V[i])*(1+L[i]/V[i]); B=de*f[jf]*100*M/V[i]*min(1.,2*h/rg); T=Z+ZR+B
            if not T>0: O[i,0]=np.nan; continue
            m=np.argmax(A); mv=np.argmax(U); S=Z+ZR
            O[i,0]=lb+m; O[i,1]=A[m]/T; O[i,2]=vb+mv; O[i,3]=U[mv]/T; O[i,4]=B/T; O[i,5]=ZR/T
            e=0.;mu=0.;m2=0.;pl_=0.; 
            for l in range(M):
                if A[l]>0:
                    w=A[l]/S; e-=w*np.log2(w); mu+=w*l
                    if lb+l<=lim[i]: pl_+=w
            for l in range(M):
                if A[l]>0: m2+=A[l]/S*(l-mu)**2
            O[i,6]=e; O[i,7]=lb+mu; O[i,8]=np.sqrt(m2); O[i,9]=pl_
            xl=lim[i]-lb; O[i,10]=A[int(xl)]/S if (xl>=0 and xl<M) else 0.
    return O
COLS=['Lhat','pL','Vhat','pV','bg','ratio_first','ent','Lmean','Lsd','p_le_lim','p_eq_lim']
def post(L,V,r,d,th,lim=None):
    cL=np.zeros((3,M+1)); cL[:,1:]=np.cumsum(th['pL'],1)
    return _post(L,V,r,d,np.full(len(L),-1.) if lim is None else lim,th['pV'],th['pL'],cL,th['phi'],th['f'],th['om'],th['de'])
def points_truth(Lbin,D,q=8,g=100):
    """Amounts certified by the points field alone: D = p*L/100 to the cent, p a multiple of 1/q per cent, L a multiple of g; unique within the bin."""
    return _pt(np.asarray(Lbin,float),np.nan_to_num(np.asarray(D,float)),q,g)
@nb.njit(parallel=True)
def _pt(L,D,q,g):
    n=len(L); T=np.full(n,np.nan); C=np.zeros(n,nb.int32); Q=np.full(n,np.nan)
    for i in nb.prange(n):
        if not D[i]>0: continue
        lb=L[i]-5000; last=-1.
        for k in range(max(1,int(100*(D[i]-.005)/(lb+M)*q)),int(100*(D[i]+.005)/max(lb,1.)*q)+2):
            p=k/q; l=np.rint(100*D[i]/p/g)*g
            if l<lb or l>=lb+M or l==last: continue
            if abs(l*p/100-D[i])<=.00501: C[i]+=1; T[i]=l; Q[i]=p; last=l
        if C[i]!=1: T[i]=np.nan
    return T,C,Q
def strict(D): return (np.abs(np.nan_to_num(D)-np.rint(np.nan_to_num(D)))>.004)
def placebo_hits(L,D,g=100,q=8,shifts=(-40000,-30000,30000,40000)):
    """share of loans certified when the bin is moved to a wrong place"""
    return np.mean([np.isfinite(points_truth(L+s,D,q,g)[0]).mean() for s in shifts])
def adapt(L,V,r,d,th,kap=60.,it=3,cap=1500,seed=0):
    """Lender-specific digit habits: empirical-Bayes update of the category prior from the lender's own binned records."""
    n=len(L); idx=np.arange(n) if n<=cap else np.sort(np.random.default_rng(seed).choice(n,cap,False)); a=[x[idx] for x in (L,V,r,d)]
    t=dict(th); m=len(idx)
    for k in range(it):
        cL=np.zeros((3,M+1)); cL[:,1:]=np.cumsum(t['pL'],1)
        aV,aD,ap,af,s=estep(*a,t['pV'],t['pL'],cL,t['phi'],t['f'],t['om'],t['de'])
        aL=np.maximum(np.cumsum(aD,1)[:,:M],0)*t['pL']; bg=s[2,0]
        u=lambda c,p:(lambda q:(q/q.sum(1,keepdims=True)))((c.sum(0)[None]+kap*p)/(c.sum()+kap))
        t=dict(t,pV=u(aV,th['pV']),pL=u(aL,th['pL']),om=float((s[1,0]+kap*th['om'])/(m+kap)),de=float((bg+kap*th['de'])/(m+kap)),phi=(ap+kap*th['phi']*th['om'])/max((ap+kap*th['phi']*th['om']).sum(),1e-12))
    return t
def recover(x,th,lim=None,minn=20,**kw):
    """x: frame of one category. Returns posterior table aligned with x. th: category-level fit."""
    A=arrays(x); O=np.full((len(x),11),np.nan); code=x['lei'].cast(pl.Categorical).to_physical().to_numpy(); o=np.argsort(code,kind='stable'); b=np.flatnonzero(np.r_[True,np.diff(code[o])!=0,True]); small=[]
    for i,j in zip(b[:-1],b[1:]):
        k=o[i:j]
        if j-i<minn: small.append(k); continue
        a=[y[k] for y in A]; O[k]=post(*a,adapt(*a,th,**kw),None if lim is None else lim[k])
    if small: k=np.concatenate(small); O[k]=post(*[y[k] for y in A],th,None if lim is None else lim[k])
    return O
@nb.njit(parallel=True)
def kern(L,V,r,d,pV):
    """Row i, column l: probability that the ending of V is one that makes amount l consistent with r (K1), and the ratio-first map (K2)."""
    n=len(L); K1=np.zeros((n,M+1),nb.float32); K2=np.zeros((n,M),nb.float32)
    for i in nb.prange(n):
        lb=L[i]-5000; vb=V[i]-5000; h=.5*10.0**(-d[i]); kv=cls(vb); il=int(lb); w=np.zeros(M+1)
        for v in range(M):
            q=pV[kv,v]; a,b=window(vb+v,r[i],h,lb)
            if b>=a: w[a-il]+=q; w[b-il+1]-=q
            x=int(np.floor(r[i]*(vb+v)/100+1e-6))-il
            if x>=0 and x<M: K2[i,x]+=q
        c=0.
        for l in range(M):
            c+=w[l]; K1[i,l]=c if c>1e-13 else 0.
    return K1[:,:M],K2
def local(L,V,r,d,th,it=400,pri=5.,tol=1e-6,mask=None):
    """Maximum-likelihood distribution of L inside ONE bin (habits of V and ratio menu kept from the category fit)."""
    K1,K2=kern(L,V,r,d,th['pV']); n=len(L)
    if mask is not None:          # mask=(ending of the limit, flag C): use the published flag as a constraint
        e,C=mask; K1[C,e+1:]=0; K2[C,e+1:]=0; K1[~C,:e+1]=0; K2[~C,:e+1]=0
    kl=cls(L[0]-5000); p0=th['pL'][kl].astype(np.float32); p=p0.copy(); ir=np.rint(r*1000).astype(int); jf=r.astype(int)
    f=th['f'][jf]*100*M/V; ph=np.maximum(th['phi'][ir],1e-9); rg=100*(M/V)*(1+L/V); B=f*np.minimum(1,10.0**(-d)/rg); om,de=th['om'],max(th['de'],.002); K2s=K2.sum(1); old=-np.inf
    for k in range(it):
        a=(1-om-de)*f*(K1@p); b=om*ph*K2s; c=de*B; T=a+b+c; ll=np.log(T).mean()
        g=((1-om-de)*f/T).astype(np.float32); w=(g@K1)*p; p=(w+pri*p0)/(w.sum()+pri); om=(b/T).mean(); de=(c/T).mean()
        if k>20 and ll-old<tol: break
        old=ll
    a=(1-om-de)*f*(K1@p); b=om*ph*K2s; c=de*B; T=a+b+c
    A=(((1-om-de)*f/T).astype(np.float32)[:,None]*K1)*p+((om*ph/T).astype(np.float32)[:,None]*K2)
    return dict(A=A,bg=c/T,p=p,om=om,de=de,it=k+1,ll=ll)
def theta(Y,c):
    import json; z=np.load(f'{R}/results/theta_{Y}_{c}.npz'); j=json.load(open(f'{R}/results/confirm_{Y}.json'))[CAT[c]]; return dict(pV=z['pV'],pL=z['pL'],phi=z['phi'],f=z['f'],om=j['om'],de=j['de'])
