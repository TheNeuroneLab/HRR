"""A supervised rival that knows the identity r=100L/V: gradient boosting on ratio-implied candidate pairs, trained on certified amounts of other lenders, softmax within loan. Usage: 57_supervised.py YEAR threads
Candidates: every amount on a $50 grid, plus every whole-dollar floor(r*v/100) and its neighbours for v a multiple of $50, that some value in the bin can match (the true pair is a candidate for most loans; the rest count as errors)."""
import sys,json,time; from lib4 import *; import lightgbm as lgb; from sklearn.isotonic import IsotonicRegression
Y=int(sys.argv[1]); nt=int(sys.argv[2]); nb.set_num_threads(nt); rng=np.random.default_rng(Y+57); X=sample(Y); out=dict(year=Y); t0=time.time()
@nb.njit
def lev(x):  # largest round step that divides x
    for k,s in enumerate((10000,5000,1000,500,100,50,25,10,5)):
        if x%s==0: return k
    return 9
@nb.njit
def cands(L,V,r,d,maxc=400):
    n=len(L); I=[];A=[];F=[]
    for i in range(n):
        lb=int(L[i]-5000); vb=int(V[i]-5000); h=.5*10.0**(-d[i]); S={0:0}; S.clear()
        for l in range(lb,lb+M,50): S[l]=1
        for v in range(vb,vb+M,50):
            for z in range(-1,2):
                l=int(np.floor(r[i]*v/100+1e-6))+z
                if l>=lb and l<lb+M: S[l]=1
        for l in S:
            lo=100*l/(r[i]+h); hi=100*l/(r[i]-h) if r[i]>h else 1e12; a=max(int(np.ceil(lo-1e-6)),vb); b=min(int(np.floor(hi+1e-6)),vb+M-1)
            if b<a: continue
            bv=9; vv=a
            for k,s in enumerate((10000,5000,1000,500,100,50,25,10,5)):
                q=((a+s-1)//s)*s
                if q<=b: bv=k; vv=q; break
            fl=1. if int(np.floor(r[i]*vv/100+1e-6))==l else 0.
            I.append(i); A.append(l); F.append((float(lev(l)),float(bv),float(b-a+1),fl,abs(100*l/vv-r[i])/h,float(l%100000)/1e3,float(vv%100000)/1e3,float(l%1000),float(vv%1000),r[i],float(d[i]),L[i]/1e3,(1. if (r[i]*8)%1==0 else 0.),(1. if abs(r[i]-round(r[i]))<1e-9 else 0.),(1. if abs(r[i]/5-round(r[i]/5))<1e-9 else 0.)))
    return np.array(I),np.array(A,dtype=np.float64),np.array(F)
def build(q,k=1000):
    L,V,r,d=arrays(q); O=[]
    for a in range(0,len(q),k): I,A,F=cands(L[a:a+k],V[a:a+k],r[a:a+k],d[a:a+k]); O.append((I+a,A,F.astype(np.float32)))
    I,A,F=[np.concatenate([o[j] for o in O]) for j in range(3)]; n=np.bincount(I,minlength=len(q)); return I,A,np.c_[F,n[I].astype(np.float32)]
CAP=100; CONF=(dict(num_leaves=15,min_data_in_leaf=1000),dict(num_leaves=63,min_data_in_leaf=300))
def soft(I,z,n,t): z=z*t; mx=np.full(n,-1e9); np.maximum.at(mx,I,z); e=np.exp(z-mx[I]); return e/np.bincount(I,e,n)[I]
for c in (0,1):
    x=X.filter(pl.col('cat')==c); ok,T,tol=certified(x); lei=x['lei'].to_numpy()[ok]; u=np.unique(lei); rng.shuffle(u); te=np.isin(lei,u[:len(u)//2]); a,b=np.flatnonzero(~te),np.flatnonzero(te); a=a[rng.permutation(len(a))]; a=np.sort(a[(pl.DataFrame({'l':lei[a]}).select(pl.int_range(pl.len()).over('l').alias('k'))['k'].to_numpy()<CAP)][:12000]); b=np.sort(rng.choice(b,min(4000,len(b)),False)); tl=np.unique(lei[a]); 
    I,A,F=build(x[ok[a]]); y=(np.abs(A-T[a][I])<=tol[a][I]).astype(int); g=np.bincount(I,minlength=len(a)); has=np.bincount(I,y,len(a))>0; keep=has[I]; vl=np.isin(lei[a],tl[:max(len(tl)//5,1)])[I]; 
    Iv=I[keep&vl]; yv=y[keep&vl]; use=np.unique(Iv); ll=lambda z,t: np.log(np.maximum(np.bincount(Iv,soft(Iv,z,len(a),t)*yv,len(a))[use],1e-9)).mean(); TS=np.arange(.3,2.01,.1); best=None
    for cf in CONF:
        m_=lgb.train(dict(objective='binary',learning_rate=.1,num_threads=nt,verbose=-1,seed=1,feature_fraction=.8,max_bin=63,**cf),lgb.Dataset(F[keep&~vl],y[keep&~vl]),150)
        for it in (25,50,100,150):
            z=m_.predict(F[keep&vl],raw_score=True,num_iteration=it); q=max((ll(z,t),t) for t in TS)
            if best is None or q[0]>best[0]: best=(q[0],q[1],it,cf); m=m_
    LL,best,IT,cfg=best; pr=lambda G: m.predict(G,raw_score=True,num_iteration=IT)
    # its confidence is calibrated on the validation lenders, all their loans, also those whose true pair is not a candidate
    def top(I_,z,n,A_): q_=soft(I_,z,n,best); o_=np.lexsort((-q_,I_)); f_=np.unique(I_[o_],return_index=True); bp_=np.zeros(n); ba_=np.zeros(n); bp_[f_[0]]=q_[o_[f_[1]]]; ba_[f_[0]]=A_[o_[f_[1]]]; return bp_,ba_
    vv=np.flatnonzero(np.isin(lei[a],tl[:max(len(tl)//5,1)])); bv_,av_=top(I[vl],pr(F[vl]),len(a),A[vl]); iso=IsotonicRegression(out_of_bounds='clip').fit(bv_[vv],np.abs(av_[vv]-T[a][vv])<=tol[a][vv])
    J,B,G=build(x[ok[b]]); p=soft(J,pr(G),len(b),best); o_=np.lexsort((-p,J)); f=np.unique(J[o_],return_index=True); bp=np.zeros(len(b)); ba=np.zeros(len(b)); bp[f[0]]=p[o_[f[1]]]; ba[f[0]]=B[o_[f[1]]]; h=np.abs(ba-T[b])<=tol[b]; pm=iso.predict(bp)
    e=lambda h,p: dict(exact=float(h.mean()),ge90=float((p>=.9).mean()),acc90=float(h[p>=.9].mean()) if (p>=.9).sum()>=30 else None,logl=None); o=dict(raw90=float((bp>=.9).mean()),rawacc=float(h[bp>=.9].mean()) if (bp>=.9).any() else None,train=len(a),test=len(b),temp=float(best),trees=IT,config=cfg,covered=float((np.bincount(J,np.abs(B-T[b][J])<=tol[b][J],len(b))>0).mean()),boost=e(h,pm))
    Q=post(*arrays(x[ok[b]]),theta(Y,c)); q=np.nan_to_num(Q[:,1]); hh=np.abs(Q[:,0]-T[b])<=tol[b]; o['ours']=e(hh,q)
    # transfer to the other agency's loans
    o['same_top']=float((np.abs(ba-Q[:,0])<1).mean()); out[CAT[c]]=o
    if c==0: Zf=fhlb(Y)[1]
    z=Zf.filter(pl.col('cat')==c); z=z[np.sort(rng.choice(len(z),min(4000,len(z)),False))]; At=z['A'].to_numpy(); J,B,G=build(z); p=soft(J,pr(G),len(z),best); o_=np.lexsort((-p,J)); f=np.unique(J[o_],return_index=True); bp=np.zeros(len(z)); ba=bp.copy(); bp[f[0]]=p[o_[f[1]]]; ba[f[0]]=B[o_[f[1]]]; Q=post(*arrays(z),theta(Y,c)); o['fhlb_boost']=e(np.abs(ba-At)<.5,iso.predict(bp)); o['fhlb_ours']=e(np.abs(Q[:,0]-At)<.5,np.nan_to_num(Q[:,1])); print(Y,c,json.dumps(o),round(time.time()-t0),'s',flush=True)
json.dump(out,open(f'{R}/results/sup_{Y}.json','w'),indent=1)
