"""Stage 4 kernel: returns joint mass and evidence, so that several bins, fee channels and outside options can be combined."""
from lib2 import *
@nb.njit(parallel=True)
def kern(L,V,r,h,tg,tw,D,hD,s,Or,hO,Fs,wF,a_,pk,At,ew,pV,pL,phi,f,om,de,qmin):
    """Per loan. D points (-1 = no information, hD half width). Or origination charge (-1 = none, hO half width) = points + lender fee F, F listed in Fs with weights wF, a_ = prob. that F is listed.
    pk: published points as k/8 per cent (0 = not published). At known amount, ew its half width.
    Out: best amount, its joint mass, evidence, mass of [At-ew,At+ew] in this bin, entropy, best value, its mass"""
    n=len(L); O=np.zeros((n,7)); K=Fs.shape[1]; kap=1/3e5
    for i in nb.prange(n):
        lb=L[i]-5000; vb=V[i]-5000; kv=cls(vb); kl=cls(lb); il=int(lb); jf=int(min(max(r[i],0),111)); sc=f[jf]*100*M/V[i]*(1-om-de); W=np.zeros(M+1); A=np.zeros(M); U=np.zeros(M); rg=100*(M/V[i])*(1+L[i]/V[i])
        B=de*f[jf]*100*M/V[i]*min(1.,2*h[i]/rg); cL=np.zeros(M+1)
        for l in range(M): cL[l+1]=cL[l]+pL[kl,l]
        for v in range(M):
            q=pV[kv,v]
            if q<qmin: continue
            a,b=window(vb+v,r[i],h[i],lb)
            if b>=a: W[a-il]+=q*sc; W[b-il+1]-=q*sc; U[v]+=q*sc*(cL[b-il+1]-cL[a-il])
        j=np.searchsorted(tg,r[i]-h[i]-1e-7)
        while j<len(tg) and tg[j]<=r[i]+h[i]+1e-7:
            for v in range(M):
                q=pV[kv,v]
                if q<qmin: continue
                x=int(np.floor(tg[j]*(vb+v)/100+1e-6))-il
                if x>=0 and x<M: A[x]+=q*om*tw[j]; U[v]+=q*om*tw[j]
            j+=1
        t=0.
        for l in range(M):
            t+=W[l]
            if t>1e-14*sc: A[l]+=t*pL[kl,l]
        if D[i]>=0 or Or[i]>=0:
            dl=D[i]-hD if D[i]>=0 else 0.; dh=D[i]+hD if D[i]>=0 else .05*L[i]; S=0.; on=s[i]/40.
            for l in range(M):
                am=lb+l; y=0.
                def_=(1-a_[i])*kap*(2*hO*100) if Or[i]>=0 else 1.
                if Or[i]>=0:
                    for k in range(K):
                        if wF[i,k]<=0: continue
                        lo=max(dl,Or[i]-Fs[i,k]-hO); hi=min(dh,Or[i]-Fs[i,k]+hO)
                        if hi<lo: continue
                        lo-=1e-4; hi+=1e-4
                        if pk[i]>0: c=1. if (pk[i]*am/800>=lo-.0051 and pk[i]*am/800<=hi+.0051) else 0.; y+=a_[i]*wF[i,k]*c
                        else:
                            c=max(0.,np.floor(hi*800/am)-max(np.ceil(lo*800/am),1.)+1); y+=a_[i]*wF[i,k]*(on*c+(1-s[i])*(hi-lo+.01)/(.05*L[i]))
                if pk[i]>0: y+=def_
                else:
                    c=max(0.,np.floor((dh+1e-4)*800/am)-max(np.ceil((dl-1e-4)*800/am),1.)+1); y+=def_*(on*c+(1-s[i])*(dh-dl)/(.05*L[i]))
                A[l]*=y; S+=y
            B*=S/M
        Z=0.
        for l in range(M): Z+=A[l]
        T=Z+B; O[i,2]=T
        if not T>0: continue
        m=np.argmax(A); O[i,0]=lb+m; O[i,1]=A[m]+B/M; mv=np.argmax(U); O[i,5]=vb+mv; O[i,6]=U[mv]
        if At[i]>0:
            q=0.
            for x in range(max(0,int(np.ceil(At[i]-ew-lb-1e-6))),min(M-1,int(np.floor(At[i]+ew-lb+1e-6)))+1): q+=A[x]+B/M
            O[i,3]=q
        e=0.
        for l in range(M):
            p=(A[l]+B/M)/T
            if p>0: e-=p*np.log2(p)
        O[i,4]=e
    return O
def K4(L,V,r,h,th,D=None,hD=.005,s=None,Or=None,hO=.005,Fs=None,wF=None,a=None,pk=None,At=None,ew=0.,qmin=5e-6):
    n=len(L); z=np.zeros(n); tg,tw=tabs(th); h=np.broadcast_to(np.asarray(h,float),(n,)).copy(); no=z-1
    return kern(L,V,r,h,tg,tw,no if D is None else D,hD,z+.3 if s is None else s,no if Or is None else Or,hO,np.zeros((n,1)) if Fs is None else Fs,np.zeros((n,1)) if wF is None else wF,z if a is None else a,z if pk is None else pk,z if At is None else At,ew,th['pV'],th['pL'],th['phi'],th['f'],th['om'],th['de'],qmin)
def both(L,V): lo,hi=100*(L-5000)/(V+5000),100*(L+5000)/(V-5000); return (lo+hi)/2,(hi-lo)/2
def menu_share(x,col):
    """lender probability that a charge is a multiple of 1/8 per cent of the amount, corrected for chance (as in lib2.sample)"""
    D=np.nan_to_num(x[col].to_numpy()); L=x['L'].to_numpy(); h=points_truth(L,D,8,1)[1]>0; h0=np.mean([points_truth(L+k,D,8,1)[1]>0 for k in (-20000,20000)],0)
    g=x.select('lei').with_columns(pl.Series('h',h.astype(float)),pl.Series('h0',np.asarray(h0,float))).filter(pl.Series(D>0)).group_by('lei').agg(pl.len().alias('m'),pl.col('h').mean(),pl.col('h0').mean())
    g=g.with_columns((((pl.col('h')-pl.col('h0'))/(1-pl.col('h0').clip(0,.95))).clip(0,1)*pl.col('m')/(pl.col('m')+10)).clip(.005,.995).alias('sc'))
    return x.select('lei').join(g.select('lei','sc'),on='lei',how='left',maintain_order='left')['sc'].fill_null(.005).to_numpy()
def fees(Y,K=10):
    """fixed part of origination charges per lender, learned from the file of year Y: value, weight, listed share"""
    x=pl.read_parquet(f'{R}/data/parquet/{Y}.parquet',columns=['lei','type','lien','pts','orig']).filter((pl.col('type')==1)&(pl.col('lien')==1)&(pl.col('pts')>0)&pl.col('orig').is_not_null()).with_columns((((pl.col('orig')-pl.col('pts'))*100).round(0)/100).alias('F'))
    f=x.group_by('lei','F').len().with_columns(pl.col('len').sum().over('lei').alias('nl'),pl.col('len').rank('ordinal',descending=True).over('lei').alias('k')).filter((pl.col('len')>=5)&(pl.col('k')<=K))
    out={}
    for l,F,c,nl in f.select('lei','F','len','nl').iter_rows(): out.setdefault(l,[]).append((F,c/nl))
    return out
def attach(x,fd,K=10):
    n=len(x); Fs=np.zeros((n,K)); w=np.zeros((n,K)); a=np.zeros(n)
    for i,l in enumerate(x['lei'].to_list()):
        q=fd.get(l)
        if q: t=sum(c for _,c in q); a[i]=min(t,.98); Fs[i,:len(q)]=[F for F,_ in q]; w[i,:len(q)]=[c/t for _,c in q]
    return Fs,w,a
def fhlb(Y):
    """HMDA sample rows with the exact amount from the FHLBank file (same rule as 32_external.py)"""
    a=ama().filter((pl.col('ny')==Y)&(pl.col('mt')==0)).with_row_index('id'); allh=pl.read_parquet(f'{R}/data/parquet/{Y}.parquet').with_row_index('hid').filter((pl.col('lien')==1)&(pl.col('type')==1)).with_columns(pl.col('rate').round(3))
    m=a.join(allh.select('hid','tract','rate','term','purch','L','V','r','purpose','occ','units','lei'),on=['tract','rate','term'],how='inner',suffix='_h').filter(((pl.col('pu')==1)==(pl.col('purpose')==1))&((pl.col('occ')==1)==(pl.col('occ_h')==1))&((pl.col('r')-pl.col('ltv')).abs()<=1.0+1e-9)&(pl.col('purch')==9))
    u=m.filter((pl.len().over('id')==1)&(pl.len().over('hid')==1)).filter((pl.col('L')-pl.col('A')).is_between(-5000+1e-9,5000)); x=sample(Y).with_columns(pl.col('rate').round(3)); key=['lei','tract','L','V','r','rate','term']
    z=x.with_row_index('xi').join(u.select(*key,'A'),on=key,how='inner'); return x,z.filter((pl.len().over('xi')==1)&(pl.len().over(key)==1)),allh
