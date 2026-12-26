"""H12: ratio rules x points rules against the informed attacker, with utility. Usage: 35_defence.py YEAR CAT threads"""
import sys,json,time; from lib2 import *
Y,c=int(sys.argv[1]),int(sys.argv[2]); nb.set_num_threads(int(sys.argv[3])); t0=time.time(); rng=np.random.default_rng(Y+900+c); th=theta(Y,c); X=sample(Y); x=X.filter((pl.col('cat')==c)&(pl.col('d')==3)); QM=5e-6; N=4000
ok,T,tol=certified(x); i=np.sort(rng.choice(len(ok),min(N,len(ok)),False)); C=x[ok[i]]; T,tol=T[i],tol[i]
pay=x.filter((pl.col('pts')>0)&(pl.col('L')>=1e5)); S=pay[np.sort(rng.choice(len(pay),min(N,len(pay)),False))]
b=.25; G=np.array([0.532,1.0,1.42,1.93,2.63,4.0]) # Laplace(b) = mixture of uniforms whose half width is Gamma(2,b); six equal-probability widths
from scipy.stats import gamma; G=np.array([gamma.ppf((k+.5)/6,2) for k in range(6)])*b
def ratio(z,rule):
    r=z['r'].to_numpy().astype(float); e=1e-9
    if rule=='dec3': return r,.0005,None
    step=dict(dec2=.01,dec1=.1,half=.5,whole=1.,two=2.,five=5.).get(rule)
    if step: return np.floor(r/step+.5+e)*step,step/2,None
    if rule=='up1': return np.ceil(r-e)-.5,.5,None
    if rule=='unif': return r+rng.uniform(-.5,.5,len(r)),.5,None
    if rule=='laplace': return r+rng.laplace(0,b,len(r)),np.tile(G,(len(r),1)),1/6/(2*G)
def points(z,rule):
    D=np.nan_to_num(z['pts'].to_numpy()).astype(float)
    if rule=='cents': return D,.005
    if rule=='pct': return np.zeros(len(D)),.005
    st=dict(dollar=1.,hundred=100.,thousand=1000.)[rule]; return np.floor(D/st+.5)*st,st/2
def run(z,a,p):
    L,V,r,_=arrays(z); rr,h,ws=ratio(z,a); D,hD=points(z,p); return go(L,V,rr,h,th,D=D,hD=hD,s=z['s'].to_numpy(),ws=ws,qmin=QM)
out=dict(year=Y,cat=c,n_cert=len(C),n_pay=len(S),grid={}); grid=[(a,'pct') for a in ('dec3','dec2','dec1','half','whole','up1','two','five','unif','laplace')]+[(a,p) for a in ('dec3','whole','up1') for p in ('cents','dollar','hundred','thousand')]
for a,p in grid:
    P=run(C,a,p); g=np.nan_to_num(P[:,1]); hit=np.abs(np.nan_to_num(P[:,0])-T)<=tol; Q=run(S,a,p); q=np.nan_to_num(Q[:,1])
    out['grid'][f'{a}|{p}']=dict(exact=float(hit.mean()),ge90=float((g>=.9).mean()),acc90=float(hit[g>=.9].mean()) if (g>=.9).any() else None,pay_post=float(q.mean()),pay_ge90=float((q>=.9).mean()),pay_ge50=float((q>=.5).mean()),bits=float(np.nanmean(Q[:,3])))
# utility on a random sample of all conventional loans of the category
z=X.filter((pl.col('cat')==c)&pl.col('rate').is_between(1,15)); z=z[np.sort(rng.choice(len(z),min(200000,len(z)),False))]; r=z['r'].to_numpy().astype(float); y=z['rate'].to_numpy(); lm=np.log(z['L'].to_numpy()); ps=100*np.nan_to_num(z['pts'].to_numpy())/z['L'].to_numpy(); U={}
def ols(rr,hi,p): A=np.c_[np.ones(len(y)),rr,hi,lm,p]; return np.linalg.lstsq(A,y,rcond=None)[0]
b0=ols(r,r>80,ps); U['base']=dict(b_ltv=float(b0[1]),b_hi=float(b0[2]),b_pts=float(b0[4]))
for a in ('dec1','half','whole','up1','two','five','unif','laplace'):
    rr,h,_=ratio(z,a); show=rr+.5 if a=='up1' else rr; hi=show>80; bb=ols(rr,hi,ps); U[a]=dict(mae=float(np.abs(rr-r).mean()),wrong80=float((hi!=(r>80)).mean()),lost80=float((~hi&(r>80)).sum()/max((r>80).sum(),1)),b_ltv=float(bb[1]/b0[1]-1),b_hi=float(bb[2]/b0[2]-1))
for p,st in (('dollar',1),('hundred',100),('thousand',1000)):
    pp=100*np.floor(np.nan_to_num(z['pts'].to_numpy())/st+.5)*st/z['L'].to_numpy(); bb=ols(r,r>80,pp); U['pts_'+p]=dict(mae=float(np.abs(pp-ps)[ps>0].mean()),b_pts=float(bb[4]/b0[4]-1))
out['utility']=U; json.dump(out,open(f'{R}/results/def_{Y}_{c}.json','w'),indent=1)
print(Y,c,len(C),len(S),round(time.time()-t0),'s'); print('  ',{k:(round(v['exact'],3),round(v['ge90'],3),round(v['pay_ge90'],4)) for k,v in out['grid'].items()}); print('  ',{k:{a:round(b,3) for a,b in v.items()} for k,v in U.items() if k in('whole','up1','laplace','unif','pts_dollar','pts_hundred')},flush=True)
