"""Publication rules against an attacker who already knows the habits of rounding and the target ratios from the files released with three decimals.
Usage: 05b_design_strong.py YEAR CATEGORY threads"""
import sys,json,time; from core import *
Y,c=int(sys.argv[1]),int(sys.argv[2]); nb.set_num_threads(int(sys.argv[3])); rng=np.random.default_rng(Y+70+c); t0=time.time(); th=theta(Y,c)
@nb.njit(parallel=True)
def attack(L,V,r,h,tg,tw,lo,hi,pV,pL,f,om,de):
    """h: half width of the published step; tg/tw: exact target ratios and weights; lo/hi: targets of loan i are tg[lo[i]:hi[i]] (sorted by published value)."""
    n=len(L); O=np.zeros((n,3))
    for i in nb.prange(n):
        lb=L[i]-5000; vb=V[i]-5000; kv=cls(vb); kl=cls(lb); il=int(lb); jf=int(min(r[i],111)); sc=f[jf]*100*M/V[i]*(1-om-de); W=np.zeros(M+1); A=np.zeros(M)
        for v in range(M):
            q=pV[kv,v]; a,b=window(vb+v,r[i],h,lb)
            if b>=a: W[a-il]+=q*sc; W[b-il+1]-=q*sc
            for j in range(lo[i],hi[i]):
                x=int(np.floor(tg[j]*(vb+v)/100+1e-6))-il
                if x>=0 and x<M: A[x]+=q*om*tw[j]
        s=0.
        for l in range(M):
            s+=W[l]
            if s>1e-14*sc: A[l]+=s*pL[kl,l]
        rg=100*(M/V[i])*(1+L[i]/V[i]); B=de*f[jf]*100*M/V[i]*min(1.,2*h/rg); T=A.sum()+B; m=np.argmax(A); O[i,0]=lb+m; O[i,1]=A[m]/T; O[i,2]=pL[kl].argmax()+lb
    return O
x=load(Y).filter((pl.col('type')==1)&pl.col('inbox')&(pl.col('cat')==c)); D=np.nan_to_num(x['pts'].to_numpy()); L=x['L'].to_numpy(); T,C,Q=points_truth(L,D,8,1); has=(D>0)&(L>=1e5)
g=x.with_columns(pl.Series('h',C>0)).filter(pl.Series(has)).group_by('lei').agg(pl.len().alias('n'),pl.col('h').mean()).filter((pl.col('n')>=50)&(pl.col('h')>.95))
ok=np.flatnonzero(x['lei'].is_in(g['lei'].to_list()).to_numpy()&(C==1)&(L>=1e5)&(x['d'].to_numpy()==3)); ok=np.sort(rng.choice(ok,min(20000,len(ok)),False)); Le,Ve,re,_=arrays(x[ok]); tol=np.ceil(.5/Q[ok])+.5; t=T[ok]
tgt=np.flatnonzero(th['phi']>1e-5)/1000.; w=th['phi'][np.rint(tgt*1000).astype(int)]; out=dict(year=Y,cat=c,n=len(ok),targets=len(tgt))
kl=np.array([cls(b) for b in Le-5000]); mode=np.array([np.argmax(th['pL'][k]) for k in range(3)])[kl]+Le-5000; out['mode']=float((np.abs(mode-t)<=tol).mean())
for name,step in (('dec3',.001),('dec2',.01),('dec1',.1),('half',.5),('dec0',1.),('grid2',2.),('grid5',5.)):
    pub=lambda z: np.floor(z/step+.5+1e-9)*step
    pt=np.rint(pub(tgt)*1000).astype(int); o=np.argsort(pt,kind='stable'); pr=np.rint(pub(re)*1000).astype(int); lo=np.searchsorted(pt[o],pr,'left'); hi=np.searchsorted(pt[o],pr,'right')
    O=attack(Le,Ve,pr/1000.,step/2,tgt[o],w[o],lo,hi,th['pV'],th['pL'],th['f'],th['om'],th['de']); hit=np.abs(O[:,0]-t)<=tol; p=O[:,1]
    out[name]=dict(exact=float(hit.mean()),post=float(p.mean()),ge90=float((p>=.9).mean()),ge70=float((p>=.7).mean()),ge50=float((p>=.5).mean()),right_ge50=float(hit[p>=.5].mean()) if (p>=.5).any() else None,err=float(np.abs(pr/1000.-re).mean()),keep80=float(((pr/1000.>80)==(re>80)).mean()),maxp=float(p.max()))
json.dump(out,open(f'{R}/results/strong_{Y}_{c}.json','w'),indent=1); print(Y,c,len(ok),'mode',round(out['mode'],3),{k:(round(v['exact'],3),round(v['ge90'],4),round(v['ge50'],3),round(v['maxp'],2)) for k,v in out.items() if isinstance(v,dict)},round(time.time()-t0),'s',flush=True)
