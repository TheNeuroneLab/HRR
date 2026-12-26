"""Other fee fields: origination charges (points plus a fee fixed by the lender) and lender credits. Usage: 45_routes.py YEAR threads"""
import sys,json; from lib4 import *
Y=int(sys.argv[1]); nb.set_num_threads(int(sys.argv[2])); rng=np.random.default_rng(Y+45); X=sample(Y); PY=Y-1 if Y>2018 else 2019; fd=fees(PY); N=6000; out=dict(year=Y,fee_year=PY)
rnd=lambda D,st: np.floor(D/st+.5)*st; up=lambda r: np.ceil(r-1e-9)-.5; TH={c:theta(Y,c) for c in (0,1)}
sc=menu_share(X,'cred'); X=X.with_columns(pl.Series('sc',sc))
def grid(q,c,T=None,tol=None,Q=None):
    th=TH[c]; L,V,r,d=arrays(q); D=np.nan_to_num(q['pts'].to_numpy()); O=np.nan_to_num(q['orig'].to_numpy(),nan=-1.); s=q['s'].to_numpy(); Fs,w,a=attach(q,fd); mh,mhw=both(L,V); res={}
    RR={'dec3':(r,half(d)),'up1':(up(r),.5),'mid':(mh,mhw)}; Dn=np.where(D>0,D,-1)
    for ra,pt,oo in (('dec3','cents','none'),('dec3','hundred','cents'),('up1','cents','none'),('up1','none','cents'),('up1','hundred','cents'),('up1','hundred','hundred'),('up1','hundred','none'),('up1','pct','cents'),('up1','pct','hundred'),('up1','pct','none'),('mid','pct','cents'),('mid','pct','hundred')):
        if pt=='pct' and Q is None: continue
        rr,h=RR[ra]; kw=dict(s=s)
        if pt=='cents': kw.update(D=Dn)
        if pt=='hundred': kw.update(D=rnd(D,100.),hD=50.)
        if pt=='pct': kw.update(pk=np.rint(Q*8))
        if oo!='none': kw.update(Or=O if oo=='cents' else rnd(O,100.),hO=.005 if oo=='cents' else 50.,Fs=Fs,wF=w,a=a)
        if pt=='pct' and oo=='none': kw={}
        P=K4(L,V,rr,h,th,**kw); p=np.nan_to_num(P[:,1]/P[:,2]); e=dict(ge90=float((p>=.9).mean()),bits=float(np.nanmean(P[:,4])))
        if T is not None: hit=np.abs(P[:,0]-T)<=tol; e.update(exact=float(hit.mean()),acc90=float(hit[p>=.9].mean()) if (p>=.9).sum()>=30 else None)
        res[f'{ra}|{pt}|{oo}']=e
    return res
for c in (0,1):
    x=X.filter((pl.col('cat')==c)&(pl.col('d')==3)&pl.col('orig').is_not_null()); ok,T,tol=certified(x); i=np.sort(rng.choice(len(ok),min(N,len(ok)),False)); q=x[ok[i]]; Q=points_truth(q['L'].to_numpy(),q['pts'].to_numpy(),8,1)[2]
    pay=x.filter((pl.col('pts')>0)&(pl.col('L')>=1e5)); S=pay[np.sort(rng.choice(len(pay),min(N,len(pay)),False))]; o=dict(cert=grid(q,c,T[i],tol[i],Q),payers=grid(S,c),listed=float(attach(S,fd)[2].mean()))
    # present practice, credits as an extra route for loans without points
    z=X.filter(pl.col('cat')==c); z=z[np.sort(rng.choice(len(z),60000,False))]; L,V,r,d=arrays(z); D=np.nan_to_num(z['pts'].to_numpy()); C=np.nan_to_num(z['cred'].to_numpy()); th=TH[c]; s=z['s'].to_numpy(); use=(D<=0)&(C>0)
    P0=K4(L,V,r,half(d),th,D=np.where(D>0,D,-1),s=s); P1=K4(L,V,r,half(d),th,D=np.where(D>0,D,np.where(use,C,-1)),s=np.where(use,z['sc'].to_numpy(),s)); p0,p1=[np.nan_to_num(P[:,1]/P[:,2]) for P in (P0,P1)]
    o['credits']=dict(share=float(use.mean()),all_before=float((p0>=.9).mean()),all_after=float((p1>=.9).mean()),cred_before=float((p0[use]>=.9).mean()),cred_after=float((p1[use]>=.9).mean())); out[CAT[c]]=o
_,z,_=fhlb(Y); z=z.join(X.select('lei','sc').unique('lei'),on='lei',how='left').with_columns(pl.col('sc').fill_null(.005))
for c in (0,1):
    q=z.filter((pl.col('cat')==c)&(pl.col('pts').fill_null(0)<=0)&(pl.col('cred').fill_null(0)>0)); L,V,r,d=arrays(q); A=q['A'].to_numpy(); e={}
    for nm,kw in (('ratio',{}),('ratio+credits',dict(D=q['cred'].to_numpy(),s=q['sc'].to_numpy()))):
        P=K4(L,V,r,half(d),TH[c],**kw); p=np.nan_to_num(P[:,1]/P[:,2]); hit=np.abs(P[:,0]-A)<.5; e[nm]=dict(exact=float(hit.mean()),ge90=float((p>=.9).mean()),acc90=float(hit[p>=.9].mean()) if (p>=.9).sum()>=30 else None)
    out[CAT[c]]['fhlb_credits']=dict(n=len(q),**e)
json.dump(out,open(f'{R}/results/routes_{Y}.json','w'),indent=1)
for c in CAT[:2]: o=out[c]; print(Y,c,'listed',round(o['listed'],2),'\n cert',{k:(round(100*v['ge90'],1),round(100*v['exact']),v['acc90'] and round(100*v['acc90'])) for k,v in o['cert'].items()},'\n payers',{k:round(100*v['ge90'],1) for k,v in o['payers'].items()},'\n credits',{k:round(100*v,1) for k,v in o['credits'].items()},o['fhlb_credits'],flush=True)
