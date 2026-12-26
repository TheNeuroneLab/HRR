"""Wider bins, fewer decimals, and the hidden home value. Usage: 47_bins.py YEAR threads"""
import sys,json; from lib4 import *
Y=int(sys.argv[1]); nb.set_num_threads(int(sys.argv[2])); rng=np.random.default_rng(Y+47); X,Z,allh=fhlb(Y); X=X if 'xi' in X.columns else X.with_row_index('xi'); out=dict(year=Y)
def wide(L,V,r,h,W,th,pv,a=None):
    """L,V 10k midpoints. Mixture over all 10k cells of the wide bins; the cell of the record is not used beyond its wide bin. Returns best amount, posterior, P(a)"""
    n=len(L); m=W//M; l0=np.floor((L-5000)/W)*W+5000; v0=np.floor((V-5000)/W)*W+5000; ii=[];ll=[];vv=[]
    for a_ in range(m):
        for b_ in range(m):
            l=l0+a_*M; v=v0+b_*M; ok=(l>=5000)&(v>=5000)&(100*(l+5000)/np.maximum(v-5000,1)>=r-h)&(100*(l-5000)/(v+5000)<=r+h); k=np.flatnonzero(ok); ii.append(k); ll.append(l[k]); vv.append(v[k])
    ii,ll,vv=map(np.concatenate,(ii,ll,vv)); P=K4(ll,vv,r[ii],h[ii],th,At=None if a is None else np.where((a[ii]>=ll-5000)&(a[ii]<ll+5000),a[ii],0)); w=pv[np.minimum(vv//M,len(pv)-1).astype(int)]; T=np.bincount(ii,P[:,2]*w,n); J=P[:,1]*w; o=np.lexsort((-J,ii)); f=np.unique(ii[o],return_index=True); best=np.zeros(n); pm=np.zeros(n); best[f[0]]=P[o[f[1]],0]; pm[f[0]]=J[o[f[1]]]; Tn=np.maximum(T,1e-300)
    return best,pm/Tn,np.bincount(ii,P[:,3]*w,n)/Tn
WS=(10000,20000,50000,100000); TH=[theta(Y,c) for c in (0,1)]; PV=[]
for c in (0,1):
    x=X.filter(pl.col('cat')==c); vb=(x['V'].to_numpy()//M).astype(int); pv=np.bincount(np.minimum(vb,1000),minlength=1001)+.5; pv=pv/pv.sum(); PV.append(pv); y=x.filter(pl.col('d')==3); ok,T,tol=certified(y); i=np.sort(rng.choice(len(ok),min(2500,len(ok)),False)); q=y[ok[i]]; T,tol=T[i],tol[i]; L,V,r,_=arrays(q); g=[]
    for W in WS:
        for d in (3,2,1,0):
            rr=np.floor(r*10**d+.5+1e-9)/10**d; h=np.full(len(r),.5*10.0**-d); b,p,_=wide(L,V,rr,h,W,TH[c],pv); hit=np.abs(b-T)<=tol; g.append(dict(W=W,d=d,N=float(np.median(10.0**(-d-2)*W*V/5e4)),exact=float(hit.mean()),ge90=float((p>=.9).mean()),acc90=float(hit[p>=.9].mean()) if (p>=.9).sum()>=30 else None,post=float(p.mean())))
    o=dict(n=len(q),grid=g)
    for nm,(q,A,t) in dict(cert=(q,T,tol),fhlb=((lambda z:(z,z['A'].to_numpy(),np.full(len(z),.5)))(Z.filter((pl.col('cat')==c)&(pl.col('d')==3))))).items():   # home value: exact amount and three-decimal ratio fix it within a few dollars
        L,V,r,dd=arrays(q); P=K4(L,V,r,half(dd),TH[c]); tv=100*A/r; tt=tv*.0005/r+100*(t-.5)/r+1; hv=np.abs(P[:,5]-tv)<=tt; p=np.nan_to_num(P[:,6]/P[:,2]); hl=np.abs(P[:,0]-A)<=t
        inb=np.abs(tv-V)<=5000+tt; o['value_'+nm]=dict(n=int(inb.sum()),tol=float(np.median(tt)),exact=float(hv[inb].mean()),pair=float((hv&hl)[inb].mean()),ge90=float((p>=.9)[inb].mean()),acc90=float(hv[inb&(p>=.9)].mean()))
    out[CAT[c]]=o
# re-identification with wide bins, FHLBank targets
z=Z[np.sort(rng.choice(len(Z),min(4000,len(Z)),False))]; tr=z['xi'].to_numpy(); a=z['A'].to_numpy(); out['reid']={}
for W in WS:
    for kind in ('ratio','noratio'):
        if kind=='noratio' and W>10000: continue
        f=lambda q: (pl.col('L')//W).cast(pl.Int64).alias('wb'); t=pl.DataFrame(dict(t=np.arange(len(a)),true=tr,a=a,tract=z['tract'].to_numpy(),wb=(np.floor(a/W)).astype(np.int64))); j=t.join(X.select('xi','tract',f(0)),on=['tract','wb'],how='inner'); K=t.join(allh.select('tract',f(0)),on=['tract','wb'],how='inner').group_by('t').len().sort('t'); k=np.zeros(len(a)); k[K['t'].to_numpy()]=K['len'].to_numpy(); q=X[j['xi'].to_numpy()]; s=np.zeros(len(q)); cat=q['cat'].to_numpy()
        for c in (0,1):
            w=np.flatnonzero(cat==c); L,V,r,d=arrays(q[w]); rr,h=(r,half(d)) if kind=='ratio' else both(L,V); s[w]=wide(L,V,rr,h,W,TH[c],PV[c],a=j['a'].to_numpy()[w])[2]
        tt=j['t'].to_numpy(); n=len(a); is_=(j['xi']==j['true']).to_numpy(); S=np.bincount(tt,s,n)+(k-np.bincount(tt,minlength=n))*1e-3*M/W; mx=np.zeros(n); np.maximum.at(mx,tt,s); own=np.zeros(n); own[tt[is_]]=s[is_]; tie=np.maximum(np.bincount(tt,s>=mx[tt]*(1-1e-9),n),1); win=(own>=mx*(1-1e-9))/tie; cf=mx/np.maximum(S,1e-300); base=np.bincount(j['t'].to_numpy()[is_],minlength=n)>0
        out['reid'][f'{W}|{kind}']=dict(n=n,found=float(base.mean()),k=float(np.median(k)),chance=float((1/np.maximum(k,1)).mean()),right=float(win.mean()),sure=float((cf>=.9).mean()),right_sure=float(win[cf>=.9].mean()))
json.dump(out,open(f'{R}/results/bins_{Y}.json','w'),indent=1)
for c in CAT[:2]: print(Y,c,[(g['W']//1000,g['d'],round(g['N'],2),round(100*g['exact']),round(100*g['ge90']),g['acc90'] and round(100*g['acc90'])) for g in out[c]['grid']],{k:{a:round(b,3) for a,b in v.items()} for k,v in out[c].items() if k.startswith('value')})
print(Y,{k:{a:round(b,3) for a,b in v.items()} for k,v in out['reid'].items()},flush=True)
