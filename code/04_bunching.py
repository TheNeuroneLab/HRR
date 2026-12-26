"""Distribution of loan amounts around the baseline limit, recovered blind to the conforming flag; the flag is the check. Usage: 04_bunching.py YEAR threads"""
import sys,json,time; from core import *
from scipy.stats import rankdata
Y=int(sys.argv[1]); nb.set_num_threads(int(sys.argv[2])); rng=np.random.default_rng(Y); t0=time.time()
LIM=pl.read_csv(f'{R}/data/limits/limits.csv',schema_overrides={'county':pl.Utf8}).filter(pl.col('year')==Y); base=float(LIM['lim1'].min()); lb=np.floor(base/M)*M
full=load(Y).filter((pl.col('type')==1)&pl.col('inbox')&(pl.col('units')==1)&pl.col('clf').is_in(['C','NC'])&pl.col('county').is_in(LIM.filter(pl.col('lim1')==base)['county'].to_list())&(pl.col('L')>=lb-100000)&(pl.col('L')<=lb+110000))
w0=full.filter((pl.col('pts')>0)); 
allp=load(Y).filter((pl.col('type')==1)&pl.col('inbox')&(pl.col('pts')>0)&(pl.col('L')>=1e5)); _h=points_truth(allp['L'].to_numpy(),allp['pts'].to_numpy(),8,1)[1]>0
MENU=allp.select('lei').with_columns(pl.Series('h',_h)).group_by('lei').agg(pl.len().alias('n'),pl.col('h').mean()).filter((pl.col('n')>=50)&(pl.col('h')>.95))['lei'].to_list(); del allp
out=dict(year=Y,base=base,bins=[]); th=[theta(Y,0),theta(Y,1)]; E=[int(base-lb)]
for b in np.arange(lb-100000,lb+100001,M):
    nn=0; un=0; H=np.zeros(M); H2=np.zeros(M); tr=[]; P=[];F=[];Q=[];its=[]; cap=5000 if b==lb else 1200
    for c in (0,1):
        u=full.filter((pl.col('L')==b+5000)&(pl.col('cat')==c)); N=len(u); nn+=N
        if N<60: continue
        u=u[np.sort(rng.choice(N,min(N,cap),False))]; q=local(*arrays(u),th[c],it=400 if b==lb else 80); A=q['A']; s=A.sum(1); g_=s>0; un+=int((~g_).sum()); u=u[np.flatnonzero(g_)]; A=A[g_]; s=s[g_]; w=N/len(u)
        H+=w*(A/s[:,None]).sum(0); its.append(q['it'])
        if b==lb:
            P.append(A[:,:E[0]+1].sum(1)/s); F.append((u['clf']=='C').to_numpy()); Q.append(np.full(len(u),w))
            C=(u['clf']=='C').to_numpy(); q2=local(*arrays(u),th[c],mask=(E[0],C)); s2=q2['A'].sum(1); k2=s2>0; H2+=N/k2.sum()*(q2['A'][k2]/s2[k2][:,None]).sum(0)
            ua=full.filter((pl.col('L')==b+5000)&(pl.col('cat')==c)&pl.col('lei').is_in(MENU)); Dd=np.nan_to_num(ua['pts'].to_numpy()); T,Cn,Qp=points_truth(ua['L'].to_numpy(),Dd,8,1); k=np.flatnonzero(Cn==1)
            if len(k)>30:
                k=np.sort(rng.choice(k,min(len(k),3000),False)); v=ua[k]; a=arrays(v); t2=dict(th[c]); K1,K2=kern(*a,t2['pV']); pp=q['p']; ir=np.rint(a[2]*1000).astype(int); f=t2['f'][a[2].astype(int)]*100*M/a[1]
                G=((1-q['om']-q['de'])*f)[:,None]*K1*pp+(q['om']*np.maximum(t2['phi'][ir],1e-9))[:,None]*K2; G/=np.maximum(G.sum(1,keepdims=True),1e-300); tol=np.ceil(.5/Qp[k])+.5; tl=np.abs(T[k]-base)<=tol; tr.append((len(k),float(tl.sum()),float(G[:,max(E[0]-1,0):E[0]+2].sum()),float((np.abs(np.argmax(G,1)+b-T[k])<=tol).sum()),float((np.abs(np.argmax(pp)+b-T[k])<=tol).sum())))

    rec=dict(bin=float(b),n=nn,unresolved=un,its=its,h100=(H.reshape(100,100).sum(1)/H.sum()).tolist(),flagC=float((full.filter(pl.col('L')==b+5000)['clf']=='C').mean()))
    if b==lb:
        P,F,W=map(np.concatenate,(P,F,Q)); rk=rankdata(P); n1=F.sum(); n0=len(F)-n1; h=H/H.sum()
        g2=H2/H2.sum(); t_=np.array(tr).sum(0) if tr else np.zeros(5); rec.update(at_limit_flag=float(g2[E[0]]),h100_flag=g2.reshape(100,100).sum(1).tolist(),truth=dict(n=int(t_[0]),true_at=t_[1]/max(t_[0],1),recov_at=t_[2]/max(t_[0],1),exact=t_[3]/max(t_[0],1),mode=t_[4]/max(t_[0],1)))
        rec.update(postC=float(h[:E[0]+1].sum()),at_limit=float(h[E[0]]),at_limit_pm=float(h[max(E[0]-50,0):E[0]+51].sum()),others={int(e):float(h[e]) for e in (3100,4350,400,8250,7200,6200,6550,6500)},auc=(rk[F].sum()-n1*(n1+1)/2)/(n1*n0),acc=float(((P>.5)==F).mean()),brier=float(((P-F)**2).mean()),brier0=float(F.mean()*(1-F.mean())),calib=[(float(P[g].mean()),float(F[g].mean()),int(g.sum())) for x in np.arange(0,1,.1) for g in [(P>=x)&(P<(x+.1 if x<.85 else 2))] if g.sum()>=40],top=[(int(k),float(h[k])) for k in np.argsort(-h)[:8]])
    out['bins'].append(rec)
json.dump(out,open(f'{R}/results/bunch_{Y}.json','w'),indent=1,default=float)
x=[q for q in out['bins'] if q['bin']==lb][0]; print(Y,base,{k:(round(v,3) if isinstance(v,float) else v) for k,v in x.items() if k in('n','at_limit_flag','truth','flagC','postC','at_limit','auc','acc','brier','brier0','top')},'n by bin',[q['n'] for q in out['bins']],round(time.time()-t0),'s',flush=True)
