"""Re-identification when the target may be missing from the file and when the adversary knows the amount only approximately. Usage: 46_openworld.py YEAR threads
Score: w_j = s_j/(sum s + k*theta*q), theta = prior odds that the target is absent, q = mean no-ratio probability of the amount among the candidates."""
import sys,json; from lib4 import *
Y=int(sys.argv[1]); nb.set_num_threads(int(sys.argv[2])); rng=np.random.default_rng(Y+46); X,Z,allh=fhlb(Y); X=X.with_row_index('xi') if 'xi' not in X.columns else X; TH=[theta(Y,c) for c in (0,1)]; out=dict(year=Y)
ok,T,tol=certified(X); keep=(X['tract'].str.len_chars()==11).to_numpy()[ok]&(tol<=1.5); ok,T=ok[keep],T[keep]; i=np.sort(rng.choice(len(ok),min(12000,len(ok)),False)); src={'cert':(ok[i],T[i]),'fhlb':(Z['xi'].to_numpy(),Z['A'].to_numpy())}; cnt=allh.group_by('tract','L').len().rename({'len':'k0'}); XX=X.select('xi','tract','L')
def cand(true,a,e):
    """candidates in every bin that the interval a-e..a+e touches"""
    t=pl.DataFrame(dict(t=np.arange(len(a)),true=true,a=a,tract=X['tract'].to_numpy()[true])); b0=np.floor((a-e)/M)*M+5000; b1=np.floor((a+e)/M)*M+5000
    f=pl.concat([t.with_columns(pl.Series('L',b0)),t.with_columns(pl.Series('L',b1)).filter(pl.Series(b1>b0))]); k=f.join(cnt,on=['tract','L'],how='inner').group_by('t').agg(pl.col('k0').sum()).sort('t'); K=np.zeros(len(a)); K[k['t'].to_numpy()]=k['k0'].to_numpy(); return f.join(XX,on=['tract','L'],how='inner'),K
def scores(j,e,kind,fee=False):
    q=X[j['xi'].to_numpy()]; s=np.zeros(len(q)); cat=q['cat'].to_numpy(); a=j['a'].to_numpy()
    for c in (0,1):
        w=np.flatnonzero(cat==c); L,V,r,d=arrays(q[w]); D=np.nan_to_num(q['pts'].to_numpy()[w]); rr,h=(r,half(d)) if kind=='ratio' else both(L,V); P=K4(L,V,rr,h,TH[c],At=a[w],ew=e,**(dict(D=np.where(D>0,D,-1),s=q['s'].to_numpy()[w]) if fee else {})); s[w]=np.nan_to_num(P[:,3]/P[:,2])
    return s
def summ(j,K,s,q0,th_,e,absent):
    n=len(K); t=j['t'].to_numpy(); is_=(j['xi']==j['true']).to_numpy(); s=s.copy(); kk=K.copy(); miss=K-np.bincount(t,minlength=n)
    if absent: s[is_]=0.; kk=kk-1; kin=np.bincount(t[~is_],minlength=n)
    S=np.bincount(t,s,n)+miss*1e-3*(2*e/10+1 if e else 1); mx=np.zeros(n); np.maximum.at(mx,t,s); own=np.zeros(n); own[t[is_]]=s[is_]; qb=np.bincount(t,q0,n)/np.maximum(np.bincount(t,minlength=n),1); cf=mx/np.maximum(S+kk*th_*qb,1e-300); u=K>=2; tie=np.bincount(t,(s>=mx[t]*(1-1e-9)),n); win=(own>=mx*(1-1e-9))/np.maximum(tie,1)
    return dict(n=int(u.sum()),right=float(win[u].mean()),sure=float((cf[u]>=.9).mean()),right_sure=float((win*(cf>=.9))[u].mean()))
for nm,(tr,a) in src.items():
    o={}
    for e in (0,50,500,1000):
        ae=a+(rng.integers(-e,e+1,len(a)) if e else 0); j,K=cand(tr,ae.astype(float),float(e)); s=scores(j,float(e),'ratio'); q0=scores(j,float(e),'both'); r_={}
        for pi in (0,.1,.25,.5):
            th_=pi/(1-pi)
            for kind,sc in (('ratio',s),('noratio',q0)):
                p=summ(j,K,sc,q0,th_,e,False); q=summ(j,K,sc,q0,th_,e,True); den=(1-pi)*p['sure']+pi*q['sure']; r_[f'{kind}|{pi}']=dict(n=p['n'],right=p['right'],sure=p['sure'],false_alarm=q['sure'],precision=(1-pi)*p['right_sure']/den if den>0 else None)
        o[e]=r_
    out[nm]=o
json.dump(out,open(f'{R}/results/open_{Y}.json','w'),indent=1)
for nm in src:
    for e in out[nm]: print(Y,nm,e,{k:[None if v is None else round(v,3) for v in q.values()] for k,q in out[nm][e].items()},flush=True)
