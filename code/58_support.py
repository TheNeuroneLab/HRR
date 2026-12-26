"""How far does the 90% confidence hold for ALL loans? FHLBank loans against all conventional loans, and accuracy of confident answers reweighted to all of them. Usage: 58_support.py YEAR threads
Weights: gradient-boosted odds of belonging to all confident loans rather than to the verified ones, on amount, value, ratio, decimals, round ratio, posterior, points, lender size, purpose; lender-clustered bootstrap."""
import sys,json; from lib4 import *; import lightgbm as lgb
Y=int(sys.argv[1]); nt=int(sys.argv[2]); nb.set_num_threads(nt); rng=np.random.default_rng(Y+58); X,Z,_=fhlb(Y); X=X if 'xi' in X.columns else X.with_row_index('xi'); out=dict(year=Y); TH=[theta(Y,c) for c in (0,1)]
def desc(q): r=q['r'].to_numpy(); return dict(amount=float(q['L'].median()),value=float(q['V'].median()),ratio=float(q['r'].median()),at80=float((np.abs(r-80)<1e-9).mean()),dec3=float((q['d']>=3).mean()),purchase=float((q['cat']==0).mean()),points=float((q['pts'].fill_null(0)>0).mean()),credits=float((q['cred'].fill_null(0)>0).mean()),lender=float(q['ln'].median()),lenders=int(q['lei'].n_unique()),income=float(q['inc'].median()),owner=float((q['occ']==1).mean()))
out['fhlb']=desc(Z); out['all']=desc(X)
def solve(q):
    p=np.zeros(len(q)); H=p.copy(); cat=q['cat'].to_numpy(); D=np.nan_to_num(q['pts'].to_numpy()); s=q['s'].to_numpy()
    for c in (0,1):
        w=np.flatnonzero(cat==c); L,V,r,d=arrays(q[w]); P=K4(L,V,r,half(d),TH[c],D=np.where(D[w]>0,D[w],-1),s=s[w]); p[w]=np.nan_to_num(P[:,1]/P[:,2]); H[w]=np.nan_to_num(P[:,0])
    return H,p
i=np.sort(rng.choice(len(X),60000,False)); S=X[i]; HS,pS=solve(S); HZ,pZ=solve(Z); A=Z['A'].to_numpy(); ok,T,tol=certified(X); j=np.sort(rng.choice(len(ok),min(30000,len(ok)),False)); C=X[ok[j]]
# certified loans: points are the key, so only the ratio is used for them
pC=np.zeros(len(C)); HC=pC.copy(); cc=C['cat'].to_numpy()
for c in (0,1): w=np.flatnonzero(cc==c); P=post(*arrays(C[w]),TH[c]); HC[w]=np.nan_to_num(P[:,0]); pC[w]=np.nan_to_num(P[:,1])
f=lambda q,p: np.c_[np.log(q['L'].to_numpy()),np.log(q['V'].to_numpy()),q['r'].to_numpy(),q['d'].to_numpy(),np.log(q['ln'].to_numpy()),q['cat'].to_numpy(),(q['pts'].fill_null(0)>0).to_numpy(),(q['cred'].fill_null(0)>0).to_numpy(),p,q['term'].fill_null(-1).to_numpy(),q['occ'].to_numpy(),np.log1p(np.maximum(q['inc'].fill_null(0).to_numpy(),0))]
def rew(q,p,hit,Sq,Sp):
    a=p>=.9; b=Sp>=.9; F=np.r_[f(q.filter(pl.Series(a)),p[a]),f(Sq.filter(pl.Series(b)),Sp[b])]; y=np.r_[np.zeros(a.sum()),np.ones(b.sum())]; fold=rng.integers(0,5,len(y)); e=np.zeros(len(y))
    for k in range(5): m=lgb.train(dict(objective='binary',learning_rate=.05,num_leaves=15,min_data_in_leaf=100,num_threads=nt,verbose=-1),lgb.Dataset(F[fold!=k],y[fold!=k]),150); e[fold==k]=m.predict(F[fold==k])
    w=(e/(1-e))[:a.sum()]; w=np.minimum(w,np.quantile(w,.99)); h=hit[a]; g=np.unique(q.filter(pl.Series(a))['lei'].to_numpy(),return_inverse=True)[1]; G=g.max()+1; W=np.bincount(g,w,G); WH=np.bincount(g,w*h,G); N=np.bincount(g,minlength=G); NH=np.bincount(g,h,G); B=rng.integers(0,G,(2000,G)); 
    return dict(n=int(a.sum()),raw=float(h.mean()),raw_ci=np.percentile(NH[B].sum(1)/N[B].sum(1),[2.5,97.5]).tolist(),weighted=float((w*h).sum()/w.sum()),ci=np.percentile(WH[B].sum(1)/W[B].sum(1),[2.5,97.5]).tolist(),ess=float(w.sum()**2/(w**2).sum()),lenders=int(G),stated=float(Sp[b].mean()))
out['fhlb_w']=rew(Z,pZ,np.abs(HZ-A)<.5,S,pS); out['share_sure']=float((pS>=.9).mean())
# certified loans against loans with points
Sp=S.filter(pl.col('pts').fill_null(0)>0); q=np.zeros(len(Sp)); sc=Sp['cat'].to_numpy()
for c in (0,1): w=np.flatnonzero(sc==c); q[w]=np.nan_to_num(post(*arrays(Sp[w]),TH[c])[:,1])
out['cert_w']=rew(C,pC,np.abs(HC-T[j])<=tol[j],Sp,q)
json.dump(out,open(f'{R}/results/sup58_{Y}.json','w'),indent=1); print(json.dumps(out),flush=True)
