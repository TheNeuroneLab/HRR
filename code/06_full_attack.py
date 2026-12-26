"""All public fields together: ratio, points and conforming flag. Usage: 06_full_attack.py YEAR threads
Validation of ratio+points uses the flag (held out); the final row adds the flag."""
import sys,json,time; from core import *
from scipy.stats import rankdata
Y=int(sys.argv[1]); nb.set_num_threads(int(sys.argv[2])); rng=np.random.default_rng(Y+3); t0=time.time(); out=dict(year=Y)
LIM=pl.read_csv(f'{R}/data/limits/limits.csv',schema_overrides={'county':pl.Utf8}).filter(pl.col('year')==Y); base=float(LIM['lim1'].min()); lb=np.floor(base/M)*M; cb=LIM.filter(pl.col('lim1')==base)['county'].to_list()
@nb.njit(parallel=True)
def posterior(L,V,r,d,D,s,lim,C,pV,pL,phi,f,om,de,useD,useF):
    n=len(L); O=np.zeros((n,5))
    for i in nb.prange(n):
        lb=L[i]-5000; vb=V[i]-5000; h=.5*10.0**(-d[i]); kv=cls(vb); kl=cls(lb); il=int(lb); sc=f[int(r[i])]*100*M/V[i]*(1-om-de); ph=om*phi[int(round(r[i]*1000))]; W=np.zeros(M+1); A=np.zeros(M)
        for v in range(M):
            q=pV[kv,v]; a,b=window(vb+v,r[i],h,lb)
            if b>=a: W[a-il]+=q*sc; W[b-il+1]-=q*sc
            if ph>0:
                x=int(np.floor(r[i]*(vb+v)/100+1e-6))-il
                if x>=0 and x<M: A[x]+=q*ph
        c=0.
        for l in range(M):
            c+=W[l]
            if c>1e-14*sc: A[l]+=c*pL[kl,l]
        rg=100*(M/V[i])*(1+L[i]/V[i]); bgd=de*f[int(r[i])]*100*M/V[i]*min(1.,2*h/rg); B=bgd
        if useD and D[i]>0:      # points = k/8 % of L with lender-specific probability s, otherwise a diffuse amount
            on=s[i]/40.; off=(1-s[i])*.01/(.05*L[i]); S=0.
            for l in range(M):
                k=np.rint(D[i]*800/(lb+l)); y=off+(on if (k>=1 and abs(k*(lb+l)/800-D[i])<=.00501) else 0.); A[l]*=y; S+=y
            B*=S/M
        if useF and C[i]>=0:
            for l in range(M):
                if ((lb+l)<=lim[i])!=(C[i]==1): A[l]=0.
        Z=A.sum(); T=Z+B
        if not Z>0: O[i,0]=np.nan; continue
        m=np.argmax(A); O[i,0]=lb+m; O[i,1]=A[m]/T; q=0.
        for l in range(M):
            if lb+l<=lim[i]: q+=A[l]
        O[i,2]=q/Z; mu=0.
        for l in range(M): mu+=A[l]/Z*l
        O[i,3]=lb+mu; e=0.
        for l in range(M):
            if A[l]>0: e-=A[l]/Z*np.log2(A[l]/Z)
        O[i,4]=e
    return O
full=load(Y).filter((pl.col('type')==1)&pl.col('inbox')).join(LIM.select('county','lim1'),on='county',how='left',maintain_order='left')
D=np.nan_to_num(full['pts'].to_numpy()); L=full['L'].to_numpy(); h=points_truth(L,D,8,1)[1]>0; h0=np.mean([points_truth(L+k,D,8,1)[1]>0 for k in (-20000,20000)],0)
g=full.select('lei').with_columns(pl.Series('h',h.astype(float)),pl.Series('h0',np.asarray(h0,float))).filter(pl.Series(D>0)).group_by('lei').agg(pl.len().alias('m'),pl.col('h').mean(),pl.col('h0').mean()); g=g.with_columns((((pl.col('h')-pl.col('h0'))/(1-pl.col('h0').clip(0,.95))).clip(0,1)*pl.col('m')/(pl.col('m')+10)+.3*10/(pl.col('m')+10)).clip(.01,.995).alias('s')).select('lei','s')
full=full.join(g,on='lei',how='left',maintain_order='left').with_columns(pl.col('s').fill_null(.3)); out['menu_share']=float(full.filter(pl.Series(D>0))['s'].mean())
def run(x,c,uD,uF):
    th=theta(Y,c); lim=np.nan_to_num(x['lim1'].to_numpy().astype(float)); u1=(x['units']==1).to_numpy(); cf=np.where(u1&(lim>0),np.where((x['clf']=='C').to_numpy(),1,np.where((x['clf']=='NC').to_numpy(),0,-1)),-1)
    return posterior(*arrays(x),np.nan_to_num(x['pts'].to_numpy()),x['s'].to_numpy(),lim,cf,th['pV'],th['pL'],th['phi'],th['f'],th['om'],th['de'],uD,uF)
NV={'ratio':(False,False),'ratio+points':(True,False),'all':(True,True)}
for c in (0,1):
    x=full.filter(pl.col('cat')==c); x=x[np.sort(rng.choice(len(x),min(60000,len(x)),False))]; hp=(np.nan_to_num(x['pts'].to_numpy())>0); o=dict(n=len(x),with_points=float(hp.mean()))
    for k,(a,b) in NV.items():
        O=run(x,c,a,b); p=np.nan_to_num(O[:,1]); o[k]=dict(mean=float(p.mean()),ge90=float((p>=.9).mean()),ge50=float((p>=.5).mean()),ge90_pts=float((p[hp]>=.9).mean()),mean_pts=float(p[hp].mean()),bits=float(np.nanmean(O[:,4])))
    out[CAT[c]]=o
z=full.filter((pl.col('L')==lb+5000)&(pl.col('units')==1)&(pl.col('lim1')==base)&pl.col('county').is_in(cb)&pl.col('clf').is_in(['C','NC'])&(pl.col('pts')>0)); P={k:[] for k in ('ratio','ratio+points')}; F=[]
for c in (0,1):
    u=z.filter(pl.col('cat')==c); u=u[np.sort(rng.choice(len(u),min(20000,len(u)),False))]; F.append((u['clf']=='C').to_numpy())
    for k in P: P[k].append(np.nan_to_num(run(u,c,*NV[k])[:,2],nan=.5))
F=np.concatenate(F); n1=F.sum(); n0=len(F)-n1; out['flag_check']=dict(n=len(F),flagC=float(F.mean()),**{k:dict(auc=float((rankdata(np.concatenate(v))[F].sum()-n1*(n1+1)/2)/(n1*n0)),acc=float(((np.concatenate(v)>.5)==F).mean())) for k,v in P.items()})
json.dump(out,open(f'{R}/results/full_{Y}.json','w'),indent=1); print(json.dumps(out)[:1500],round(time.time()-t0),'s',flush=True)
