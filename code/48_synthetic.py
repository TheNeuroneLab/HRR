"""Data with known truth drawn from the fitted model; does the learner find the habits, and how many iterations does it need? Usage: 48_synthetic.py YEAR CAT threads"""
import sys,json; from lib4 import *
Y,c=int(sys.argv[1]),int(sys.argv[2]); nb.set_num_threads(int(sys.argv[3])); rng=np.random.default_rng(Y+48+c); th=theta(Y,c); X=sample(Y).filter(pl.col('cat')==c)
def draw(n):
    m=int(n*1.4)+500; Vb=X['V'].to_numpy()[rng.integers(0,len(X),m)]-5000; kv=np.array([cls(b) for b in Vb]); V=np.zeros(m); L=np.zeros(m)
    for k in range(3): w=kv==k; V[w]=Vb[w]+rng.choice(M,w.sum(),p=th['pV'][k]/th['pV'][k].sum())
    rf=rng.random(m)<th['om']; f=th['f']/th['f'].sum(); r0=rng.choice(len(f),m,p=f)+rng.random(m); lb=np.floor(r0*V/100/M)*M; kl=np.array([cls(b) for b in lb])
    for k in range(3): w=kl==k; L[w]=lb[w]+rng.choice(M,w.sum(),p=th['pL'][k]/th['pL'][k].sum())
    ph=th['phi']/th['phi'].sum(); rt=rng.choice(len(ph),m,p=ph)/1000.; L=np.where(rf,np.floor(rt*V/100+1e-6),L); r=np.where(rf,rt,np.round(100*L/np.maximum(V,1),3)); ok=np.flatnonzero((L>=25000)&(V>=30000)&(r>5)&(r<110))[:n]; L,V,r,rf=L[ok],V[ok],r[ok],rf[ok]
    return np.floor(L/M)*M+5000,np.floor(V/M)*M+5000,r,np.full(len(r),3,np.int64),L,V,rf
tv=lambda a,b: float(.5*np.abs(a/a.sum()-b/b.sum()).sum()); pool=lambda t,k,w: (w[:,None]*t[k]).sum(0)
te=draw(20000); wL=np.bincount([cls(b) for b in te[0]-5000],minlength=3)/len(te[0]); wV=np.bincount([cls(b) for b in te[1]-5000],minlength=3)/len(te[1])
g=np.zeros(M); g[:]=.1/M; g[::1000]+=.4/10; g[::100]+=.3/100; g[::10]+=.2/1000
def ev(t):
    P=post(*te[:4],t); h=np.abs(P[:,0]-te[4])<.5; p=np.nan_to_num(P[:,1]); return dict(exact=float(h.mean()),post=float(p.mean()),value=float((np.abs(P[:,2]-te[5])<.5).mean()),ge90=float((p>=.9).mean()),acc90=float(h[p>=.9].mean()))
out=dict(year=Y,cat=c,omega=float(th['om']),oracle=ev(th),start=dict(L=tv(g,pool(th,'pL',wL)),V=tv(g,pool(th,'pV',wV))),learn={})
for n in (300,1000,3000,10000,30000,100000):
    rs=[]
    for _ in range(3 if n<=3000 else 1): t=fit(*draw(n)[:4],it=10); rs.append(dict(tvL=tv(pool(t,'pL',wL),pool(th,'pL',wL)),tvV=tv(pool(t,'pV',wV),pool(th,'pV',wV)),om=float(t['om']),**ev(t)))
    out['learn'][n]={k:float(np.mean([q[k] for q in rs])) for k in rs[0]}
# iterations on the real file
x=X; ok,T,tol=certified(x); i=np.sort(rng.choice(len(ok),min(5000,len(ok)),False)); C=arrays(x[ok[i]]); fr=np.setdiff1d(np.arange(len(x)),ok); s=np.sort(rng.choice(fr,30000,False)); B=arrays(x[s]); out['iter']={}
for k in (1,2,3,4,5,7,10,15,20): t=fit(*B,it=k); P=post(*C,t); h=np.abs(P[:,0]-T[i])<=tol[i]; p=np.nan_to_num(P[:,1]); out['iter'][k]=dict(ll=float(t['ll'][-1]),exact=float(h.mean()),ge90=float((p>=.9).mean()),acc90=float(h[p>=.9].mean()) if (p>=.9).sum()>=30 else None)
json.dump(out,open(f'{R}/results/syn_{Y}_{c}.json','w'),indent=1); print(Y,c,'oracle',out['oracle'],'start',out['start'],'om',round(out['omega'],3)); [print('  n',k,{a:round(b,3) for a,b in v.items()}) for k,v in out['learn'].items()]; print('  iter',{k:(round(v['ll'],4),round(v['exact'],3),round(v['ge90'],3)) for k,v in out['iter'].items()},flush=True)
