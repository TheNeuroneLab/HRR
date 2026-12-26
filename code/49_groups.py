"""Who is exposed, and how many bits remain. Usage: 49_groups.py YEAR threads"""
import sys,json; from lib4 import *
Y=int(sys.argv[1]); nb.set_num_threads(int(sys.argv[2])); rng=np.random.default_rng(Y+49); X=sample(Y); out=dict(year=Y)
for c in (0,1):
    x=X.filter(pl.col('cat')==c); x=x[np.sort(rng.choice(len(x),min(150000,len(x)),False))]; th=theta(Y,c); L,V,r,d=arrays(x); D=np.nan_to_num(x['pts'].to_numpy()); D=np.where(D>0,D,-1); s=x['s'].to_numpy(); P=K4(L,V,r,half(d),th); G=K4(L,V,r,half(d),th,D=D,s=s); k=slice(0,len(L),5); m,h=both(L[k],V[k]); N=K4(L[k],V[k],m,h,th); p,g=[np.nan_to_num(q[:,1]/q[:,2]) for q in (P,G)]; pay=D>0
    o=dict(n=len(L),bits=dict(none=float(np.nanmean(N[:,4])),ratio=float(np.nanmean(P[:,4])),fee=float(np.nanmean(G[:,4])),payers=float(np.nanmean(G[pay,4])),payers_ratio=float(np.nanmean(P[pay,4]))),hist={nm:(np.histogram(q[:,4],bins=np.arange(0,14.01,.5))[0]/len(q)).tolist() for nm,q in (('none',N),('ratio',P),('fee',G))},groups={})
    inc=x['inc'].to_numpy(); med=np.nanquantile(inc[inc>0],[1/3,2/3]) if (inc>0).any() else [0,0]
    A=dict(amount=[(f'{a}-{b}',(L>=a*1e3)&(L<b*1e3)) for a,b in ((25,100),(100,200),(200,300),(300,400),(400,600),(600,1000),(1000,10000))],ltv=[(f'{a}-{b}',(r>a)&(r<=b)) for a,b in ((5,50),(50,60),(60,70),(70,75),(75,79.9995),(79.9995,80.0005),(80.0005,90),(90,95),(95,110))],income=[('low',(inc>0)&(inc<=med[0])),('middle',(inc>med[0])&(inc<=med[1])),('high',inc>med[1])],occupancy=[('owner',x['occ'].to_numpy()==1),('other',x['occ'].to_numpy()!=1)],decimals=[(str(k_),d==k_) for k_ in (0,1,2,3,4,5,6)])
    for nm,z in A.items(): o['groups'][nm]={a:dict(n=int(w.sum()),ratio=float((p[w]>=.9).mean()),fee=float((g[w]>=.9).mean())) for a,w in z if w.sum()>=200}
    st=x['state'].to_numpy(); o['groups']['state']={u:dict(n=int((st==u).sum()),ratio=float((p[st==u]>=.9).mean()),fee=float((g[st==u]>=.9).mean())) for u in np.unique(st) if (st==u).sum()>=500}; out[CAT[c]]=o
json.dump(out,open(f'{R}/results/groups_{Y}.json','w'),indent=1)
for c in CAT[:2]: o=out[c]; print(Y,c,{k:round(v,2) for k,v in o['bits'].items()}); [print('   ',k,{a:(round(100*b['ratio']),round(100*b['fee'])) for a,b in v.items()}) for k,v in o['groups'].items() if k!='state']; q=[b['fee'] for b in o['groups']['state'].values()]; print('    state range fee',round(min(q),2),round(max(q),2),flush=True)
