"""Attacker that combines ratio, points, origination charges, lender credits and total loan costs, each exact or rounded, and can relearn the habits from the coarsened file."""
from lib7 import *
@nb.njit
def valid(lo,hi,X,hX,F,w,a,P):
    """fees that are compatible with the known range [lo,hi] of the percentage charge: bounds and weights in P. Returns their number"""
    n=0
    for k in range(len(F)):
        if w[k]<=0: continue
        l=max(lo,X-F[k]-hX); h=min(hi,X-F[k]+hX)
        if h<l: continue
        P[n,0]=l-1e-4; P[n,1]=h+1e-4; P[n,2]=a*w[k]; n+=1
    return n
@nb.njit
def chan(am,s,P,n,a,cap,yd,hX):
    """likelihood of a total = percentage charge + listed fee; percentage charge = k/8 % of am with prob. s, else spread evenly up to cap. A total not explained by a listed fee says nothing beyond the points (yd)"""
    y=(1-a)*yd*(2*hX+.01)/1e4
    for k in range(n):
        c=max(0.,np.floor(P[k,1]*800/am)-max(np.ceil(P[k,0]*800/am),1.)+1); y+=P[k,2]*(s/40.*c+(1-s)*(P[k,1]-P[k,0]+.01)/cap)
    return y
@nb.njit(parallel=True)
def kern8(L,V,r,h,tg,tw,D,hD,s,O,hO,so,FO,wO,aO,C,hC,sc,T,hT,FT,wT,aT,At,pV,pL,phi,f,om,de,qmin,acc):
    """D points (<=0 none), O origination charges (<0 not used), C credits (<=0 none), T total costs (<0 not used)"""
    n=len(L); Z_=np.zeros((n,6)); nt=nb.get_num_threads(); GL=np.zeros((nt,3,M)); GV=np.zeros((nt,3,M)); gs=np.zeros((nt,8)); 
    for t_ in nb.prange(nt):
        W=np.zeros(M+1); A=np.zeros(M); U1=np.zeros(M); mu=np.ones(M); PO=np.zeros((64,3)); PT=np.zeros((64,3))
        for i in range(t_*n//nt,(t_+1)*n//nt):
            lb=L[i]-5000; vb=V[i]-5000; kv=cls(vb); kl=cls(lb); il=int(lb); jf=int(min(max(r[i],0),111)); sc_=f[jf]*100*M/V[i]*(1-om-de); W[:]=0.; A[:]=0.; rg=100*(M/V[i])*(1+L[i]/V[i]); B=de*f[jf]*100*M/V[i]*min(1.,2*h[i]/rg)
            # fee likelihood for each amount
            cap=.05*L[i]; anyf=D[i]>0 or O[i]>=0 or C[i]>0 or T[i]>=0; S=0.
            if anyf:
                lo=max(D[i]-hD,0.) if D[i]>0 else 0.; hi=D[i]+hD if D[i]>0 else cap
                uO=O[i]>=0 and aO[i]>.02; uT=T[i]>=0 and aT[i]>.02; nO=valid(lo,hi,O[i],hO,FO[i],wO[i],aO[i],PO) if uO else 0; nT=valid(lo,hi,T[i],hT,FT[i],wT[i],aT[i],PT) if uT else 0; ss=s[i] if D[i]>0 else so[i]
                for l in range(M):
                    am=lb+l; y=1.; yd=1.
                    if D[i]>0:
                        c=max(0.,np.floor((hi+1e-4)*800/am)-max(np.ceil((lo-1e-4)*800/am),1.)+1); yd=s[i]/40.*c+(1-s[i])*(hi-lo)/cap; y=yd
                    if nO>0: y*=chan(am,ss,PO,nO,aO[i],cap,yd,hO)/max(yd,1e-12)
                    if nT>0: y*=chan(am,ss,PT,nT,aT[i],cap,yd,hT)/max(yd,1e-12)
                    if C[i]>0:
                        c=max(0.,np.floor((C[i]+hC+1e-4)*800/am)-max(np.ceil((C[i]-hC-1e-4)*800/am),1.)+1); y*=sc[i]/40.*c+(1-sc[i])*2*hC/cap
                    mu[l]=y; S+=y
                for l in range(M): mu[l]*=M/S if S>0 else 1.
            else: mu[:]=1.
            for v in range(M):
                q=pV[kv,v]
                if q<qmin: continue
                a,b=window(vb+v,r[i],h[i],lb)
                if b>=a: W[a-il]+=q*sc_; W[b-il+1]-=q*sc_
            j0=np.searchsorted(tg,r[i]-h[i]-1e-7); j=j0; ZR=0.
            while j<len(tg) and tg[j]<=r[i]+h[i]+1e-7:
                for v in range(M):
                    q=pV[kv,v]
                    if q<qmin: continue
                    x=int(np.floor(tg[j]*(vb+v)/100+1e-6))-il
                    if x>=0 and x<M: A[x]+=q*om*tw[j]*mu[x]; ZR+=q*om*tw[j]*mu[x]
                j+=1
            t=0.; ZA=0.
            for l in range(M):
                t+=W[l]; U1[l]=0.
                if t>1e-14*sc_: U1[l]=t*pL[kl,l]*mu[l]; ZA+=U1[l]; A[l]+=U1[l]
            Tt=ZR+ZA+B; Z_[i,2]=Tt
            if not Tt>0: continue
            m=np.argmax(A); Z_[i,0]=lb+m; Z_[i,1]=(A[m]+B/M*mu[m])/Tt; e=0.
            for l in range(M):
                p=(A[l]+B/M*mu[l])/Tt
                if p>0: e-=p*np.log2(p)
            Z_[i,4]=e
            if At[i]>0:
                x=int(At[i]-lb)
                if x>=0 and x<M: Z_[i,3]=(A[x]+B/M*mu[x])/Tt
            if acc:
                gs[t_,0]+=np.log(Tt); gs[t_,1]+=ZR/Tt; gs[t_,2]+=B/Tt
                for l in range(M): GL[t_,kl,l]+=U1[l]/Tt
                c=0.; cs=np.zeros(M+1)
                for l in range(M): cs[l+1]=cs[l]+pL[kl,l]*mu[l]
                for v in range(M):
                    q=pV[kv,v]
                    if q<qmin: continue
                    a,b=window(vb+v,r[i],h[i],lb)
                    if b>=a: GV[t_,kv,v]+=q*sc_*(cs[b-il+1]-cs[a-il])/Tt
                j=j0
                while j<len(tg) and tg[j]<=r[i]+h[i]+1e-7:
                    for v in range(M):
                        q=pV[kv,v]
                        if q<qmin: continue
                        x=int(np.floor(tg[j]*(vb+v)/100+1e-6))-il
                        if x>=0 and x<M: GV[t_,kv,v]+=q*om*tw[j]*mu[x]/Tt
                    j+=1
    return Z_,GL.sum(0),GV.sum(0),gs.sum(0)
def run8(L,V,r,h,th,ch=None,At=None,qmin=5e-6,acc=False):
    n=len(L); z=np.zeros(n); no=z-1; o1=np.zeros((n,1)); c=dict(D=z,hD=.005,s=z+.3,O=no,hO=.005,so=z,FO=o1,wO=o1,aO=z,C=z,hC=.005,sc=z,T=no,hT=.005,FT=o1,wT=o1,aT=z); c.update(ch or {}); tg,tw=tabs(th); h=np.broadcast_to(np.asarray(h,float),(n,)).copy()
    return kern8(L,V,r,h,tg,tw,c['D'],c['hD'],c['s'],c['O'],c['hO'],c['so'],c['FO'],c['wO'],c['aO'],c['C'],c['hC'],c['sc'],c['T'],c['hT'],c['FT'],c['wT'],c['aT'],z if At is None else At,th['pV'],th['pL'],th['phi'],th['f'],th['om'],th['de'],qmin,acc)
def relearn(q,h,th,ch,it=5,kap=2000.):
    """EM on the coarsened file, started from (and shrunk toward) the habits of earlier releases"""
    t=dict(th); ll=[]
    for _ in range(it):
        _,GL,GV,gs=run8(*q,h,t,ch,acc=True); n=len(q[0]); ll.append(gs[0]/n); u=lambda G,p:(G+kap*p)/(G+kap*p).sum(1,keepdims=True); t=dict(t,pL=u(GL,th['pL']),pV=u(GV,th['pV']),om=float(gs[1]/n),de=max(float(gs[2]/n),1e-3))
    return t,ll
r100=lambda D: np.floor(D/100+.5)*100
def lists(Y):
    """fee schedules by lender from the file of year Y: O-D for payers, O for non-payers, T-O"""
    x=pl.read_parquet(f'{R}/data/parquet/{Y}.parquet',columns=['lei','type','lien','pts','orig','costs']).filter((pl.col('type')==1)&(pl.col('lien')==1)&pl.col('orig').is_not_null()).with_columns(pl.col('pts').fill_null(0.)).with_columns((pl.col('orig')-pl.col('pts')).round(2).alias('F'),(pl.col('costs')-pl.col('orig')).round(2).alias('S'))
    def top(y,c,K):
        f=y.filter(pl.col(c).is_not_null()&(pl.col(c)>=0)).group_by('lei',c).len().with_columns(pl.col('len').sum().over('lei').alias('nl'),pl.col('len').rank('ordinal',descending=True).over('lei').alias('k')).filter((pl.col('len')>=5)&(pl.col('k')<=K)); o={}
        for l,F,n,N in f.select('lei',c,'len','nl').iter_rows(): o.setdefault(l,[]).append((F,n/N))
        return o
    return top(x.filter(pl.col('pts')>0),'F',10),top(x.filter(pl.col('pts')<=0),'F',5),top(x,'S',5)
def channels(q,LS):
    """raw channel inputs in cents"""
    n=len(q); D=np.nan_to_num(q['pts'].to_numpy()).astype(float); O=np.nan_to_num(q['orig'].to_numpy(),nan=-1.).astype(float); T=np.nan_to_num(q['costs'].to_numpy(),nan=-1.).astype(float); C=np.nan_to_num(q['cred'].to_numpy()).astype(float); fp,fn,fs=LS; K=10; FO=np.zeros((n,K)); wO=FO.copy(); aO=np.zeros(n); FT=np.zeros((n,25)); wT=FT.copy(); aT=np.zeros(n)
    for i,l in enumerate(q['lei'].to_list()):
        g=(fp.get(l) if D[i]>0 else [(0.,.5)]+[(F,.5*c) for F,c in (fn.get(l) or []) if F>0]) or [(0.,.3)]; g=g[:K]; t=sum(c for _,c in g); aO[i]=min(t,.98); FO[i,:len(g)]=[F for F,_ in g]; wO[i,:len(g)]=[c/t for _,c in g]
        b=fs.get(l)
        if b: 
            tb=sum(c for _,c in b); m=[(F+S,c*e) for F,c in g[:5] for S,e in b[:5]]; tm=sum(c for _,c in m); aT[i]=min(aO[i]*tb,.98); FT[i,:len(m)]=[F for F,_ in m]; wT[i,:len(m)]=[c/tm for _,c in m]
    return dict(D=D,O=O,T=T,C=C,FO=FO,wO=wO,aO=aO,FT=FT,wT=wT,aT=aT,s=q['s'].to_numpy(),so=q['so'].to_numpy(),sc=q['sc'].to_numpy())
def coarse(ch,rule):
    """rule: letters of the fields rounded to $100 (D points, O origination charges, C credits, T total costs)"""
    c=dict(ch)
    for k in 'DOCT':
        if k in rule: v=c[k]; c[k]=np.where(v>0,r100(v),v) if k in 'DC' else np.where(v>=0,r100(v),v); c['h'+k]=50.
    return c
