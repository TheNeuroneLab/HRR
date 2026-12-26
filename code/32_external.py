"""H8, H9, H10 on FHLBank loans with exact amounts. Usage: 32_external.py YEAR threads"""
import sys,json,time; from lib2 import *
Y=int(sys.argv[1]); nb.set_num_threads(int(sys.argv[2])); t0=time.time(); out=dict(year=Y); rng=np.random.default_rng(Y+500)
a=ama().filter((pl.col('ny')==Y)&(pl.col('mt')==0)); out['fhlb']=len(a)
allh=pl.read_parquet(f'{R}/data/parquet/{Y}.parquet').with_row_index('hid').filter((pl.col('lien')==1)&(pl.col('type')==1)).with_columns(pl.col('rate').round(3))
a=a.with_row_index('id'); m=a.join(allh.select('hid','tract','rate','term','purch','L','V','r','purpose','occ','units','lei'),on=['tract','rate','term'],how='inner',suffix='_h').filter(((pl.col('pu')==1)==(pl.col('purpose')==1))&((pl.col('occ')==1)==(pl.col('occ_h')==1))&((pl.col('r')-pl.col('ltv')).abs()<=1)&(pl.col('purch')==9))
u=m.filter((pl.len().over('id')==1)&(pl.len().over('hid')==1)).with_columns(((pl.col('L')-pl.col('A')-.0).is_between(-5000+1e-9,5000)).alias('inb')); out['matched']=len(u); out['in_bin']=float(u['inb'].mean()); u=u.filter('inb')
x=sample(Y); key=['lei','tract','L','V','r','rate','term']; x=x.with_columns(pl.col('rate').round(3)); u=u.with_columns(pl.col('r'))
z=x.with_row_index('xi').join(u.select(*key,'A'),on=key,how='inner'); z=z.filter((pl.len().over('xi')==1)&(pl.len().over(key)==1)); out['usable']=len(z)
for c in (0,1):
    q=z.filter(pl.col('cat')==c)
    if len(q)<100: continue
    th=theta(Y,c); L,V,r,d=arrays(q); A=q['A'].to_numpy(); D=np.nan_to_num(q['pts'].to_numpy()); kl=np.array([cls(b) for b in L-5000]); o=dict(n=len(q),lenders=q['lei'].n_unique())
    P=post(L,V,r,d,th); G=go(L,V,r,half(d),th,D=D,s=q['s'].to_numpy()); hit=np.abs(P[:,0]-A)<.5; p=np.nan_to_num(P[:,1]); g=np.nan_to_num(G[:,1]); hg=np.abs(G[:,0]-A)<.5
    w=q['lei'].cast(pl.Categorical).to_physical().to_numpy(); w=np.unique(w,return_inverse=True)[1]; nl=w.max()+1; H=np.bincount(w,hit,nl); N=np.bincount(w,minlength=nl); bs=[]
    for _ in range(1000): k=rng.integers(0,nl,nl); bs.append(H[k].sum()/N[k].sum())
    mode=L-5000+np.array([th['pL'][k].argmax() for k in range(3)])[kl]
    o.update(exact=float(hit.mean()),ci=[float(np.quantile(bs,.025)),float(np.quantile(bs,.975))],post=float(p.mean()),mode=float((np.abs(mode-A)<.5).mean()),naive100=float((np.abs(np.rint(r*V/100/1000)*1000-A)<.5).mean()),within500=float((np.abs(P[:,0]-A)<=500).mean()),ge90=float((p>=.9).mean()),acc90=float(hit[p>=.9].mean()) if (p>=.9).any() else None,mae=float(np.nanmean(np.abs(P[:,7]-A))),mae_mid=float(np.abs(L-A).mean()),
      points=dict(exact=float(hg.mean()),ge90=float((g>=.9).mean()),acc90=float(hg[g>=.9].mean()) if (g>=.9).any() else None))
    lo_,hi_=100*(L-5000)/(V+5000),100*(L+5000)/(V-5000); NB=go(L,V,(lo_+hi_)/2,(hi_-lo_)/2,th,qmin=5e-6); o['bothbins']=dict(exact=float((np.abs(NB[:,0]-A)<.5).mean()),ge90=float((np.nan_to_num(NB[:,1])>=.9).mean()))
    o['calib']=[[lo,hi,int(k.sum()),float(p[k].mean()),float(hit[k].mean())] for lo,hi in ((0,.1),(.1,.3),(.3,.5),(.5,.7),(.7,.9),(.9,.97),(.97,1.01)) for k in [(p>=lo)&(p<hi)] if k.sum()>0]
    # habits against exact endings of all conventional FHLBank loans of the year and purpose
    e=a.filter(((pl.col('pu')==1)==(c==0))&(pl.col('A')>=25000))['A'].to_numpy(); e=np.rint(e); b=np.floor(e/M)*M; kk=np.array([cls(v) for v in b]); end=(e-b).astype(int); n=len(end)
    tr=np.zeros((3,M)); np.add.at(tr,(kk,end),1); sh=tr.sum(1)/n; start=np.full(M,.1/M); start[::1000]+=.4/10; start[::100]+=.3/100; start[::10]+=.2/1000; start/=start.sum(); mix=lambda q:(sh[:,None]*q).sum(0); T=tr.sum(0)/n; L1=mix(th['pL'])
    tv=lambda u,v: float(.5*np.abs(u-v).sum()); half1=np.random.default_rng(1).permutation(n)<n//2; s1=np.bincount(end[half1],minlength=M)/half1.sum(); s2=np.bincount(end[~half1],minlength=M)/(~half1).sum()
    gr=np.arange(0,M,500); o['habits']=dict(n=n,tv_learned=tv(T,L1),tv_start=tv(T,start),tv_uniform=tv(T,np.full(M,1/M)),tv_split=tv(s1,s2),corr500=float(np.corrcoef(T[gr],L1[gr])[0,1]),k1000_true=float(T[::1000].sum()),k1000_learned=float(L1[::1000].sum()),zero_true=float(T[0]),zero_learned=float(L1[0]),five_true=float(T[5000]),five_learned=float(L1[5000]))
    out[CAT[c]]=o
# H10: which HMDA record belongs to an FHLBank loan, given tract and exact amount only
z=z.with_row_index('t'); cand=allh.select('hid','tract','L').rename({'L':'Lb'}); pr=z.select('t','tract','L','A').join(allh.select('tract','L','lei','V','r','rate','term').with_columns(pl.lit(1).alias('one')),on=['tract','L'],how='inner'); k=pr.group_by('t').len().rename({'len':'k'})
xx=x.with_row_index('xi').select('xi','tract','L'); j=z.select('t','tract','L','A','xi').rename({'xi':'true'}).join(xx,on=['tract','L'],how='inner'); q=x[j['xi'].to_numpy()].with_columns(pl.Series('A',j['A'])); sc=np.zeros((len(j),3))
for c in (0,1):
    i=np.flatnonzero((q['cat']==c).to_numpy())
    if len(i)==0: continue
    y=q[i]; th=theta(Y,c); L,V,r,d=arrays(y); A=y['A'].to_numpy(); lo_,hi_=100*(L-5000)/(V+5000),100*(L+5000)/(V-5000); sc[i,2]=go(L,V,(lo_+hi_)/2,(hi_-lo_)/2,th,At=A,qmin=5e-6)[:,2]
    sc[i,0]=go(L,V,r,half(d),th,At=A)[:,2]; sc[i,1]=go(L,V,r,half(d),th,D=np.nan_to_num(y['pts'].to_numpy()),s=y['s'].to_numpy(),At=A)[:,2]
j=j.with_columns(pl.Series('s0',sc[:,0]),pl.Series('s1',sc[:,1]),pl.Series('s2',sc[:,2]),(pl.col('xi')==pl.col('true')).alias('is')); res={}
g=j.join(k,on='t').group_by('t').agg(pl.col('k').first(),pl.len().alias('kin'),*[x_ for n_ in ('s0','s1','s2') for x_ in (pl.col(n_).max().alias(n_+'m'),pl.col(n_).sum().alias(n_+'S'),pl.col(n_).filter(pl.col('is')).first().alias(n_+'t'),(pl.col(n_)>=pl.col(n_).max()*(1-1e-9)).sum().alias(n_+'n'))])
ref={}  # records outside the sample (no usable ratio) receive the average density 1e-4 x bin share
K=g['k'].to_numpy().astype(float); miss=K-g['kin'].to_numpy()
for n_,nm in (('s0','ratio'),('s1','ratio+points'),('s2','bothbins')):
    mx,S,tt,nn=[g[n_+w].to_numpy() for w in ('m','S','t','n')]; S=S+miss*1e-3; ok=(tt>=mx*(1-1e-9))/nn; conf=mx/S
    f=lambda w: dict(n=int(w.sum()),k=float(K[w].mean()),bins=float((1/K[w]).mean()),bins_usable=float((1/(K-miss)[w]).mean()),attack=float(ok[w].mean()),conf90=float((conf[w]>=.9).mean()),conf90_right=float(ok[w&(conf>=.9)].mean()) if (w&(conf>=.9)).any() else None)
    res[nm]=dict(all=f(K>=1),shared=f(K>=2),k2=f(K==2),k3_5=f((K>=3)&(K<=5)),k6=f(K>=6))
out['reid']=res; out['alone']=float((K==1).mean())
json.dump(out,open(f'{R}/results/ext_{Y}.json','w'),indent=1)
print(Y,'matched',out['matched'],'in bin',round(out['in_bin'],4),'usable',out['usable'],round(time.time()-t0),'s')
for c in CAT[:2]:
    if c in out: o=out[c]; print(' ',c,o['n'],o['lenders'],'exact %.3f'%o['exact'],np.round(o['ci'],3),'mode %.3f naive %.3f'%(o['mode'],o['naive100']),'ge90 %.3f acc90 %s'%(o['ge90'],o['acc90']),'pts',o['points'],{k:round(v,3) for k,v in o['habits'].items()})
print('  reid shared',res['bothbins']['shared'],res['ratio']['shared'],res['ratio+points']['shared'],'all',res['ratio']['all'],flush=True)
