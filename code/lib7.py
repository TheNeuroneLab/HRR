"""Stage 7 (reviewer round). Shared: targets and candidates for the record search with extra knowledge; scores; summary."""
from lib4 import *
FIELDS=['lei','tract','L','V','r','d','purpose','term','cat','pts','s','rate','rd','cred','orig','costs','inc','purch','county','state','occ']
def targets(Y,rng,ncert=12000):
    """FHLBank loans (exact amount from the other agency) and certified loans. Returns X (records with a usable ratio), counts source allh, dict name->(row index in X, amount)."""
    X,Z,allh=fhlb(Y); X=X if 'xi' in X.columns else X.with_row_index('xi'); ok,T,tol=certified(X); keep=(X['tract'].str.len_chars()==11).to_numpy()[ok]&(tol<=1.5); ok,T=ok[keep],T[keep]; i=np.sort(rng.choice(len(ok),min(ncert,len(ok)),False))
    return X,allh,{'fhlb':(Z['xi'].to_numpy(),Z['A'].to_numpy()),'cert':(ok[i],T[i])}
def pairs(X,allh,tr,a):
    """all records of the tract and bin of each target. usable=1: the record is in X and gets a score. t target, own true record"""
    t=pl.DataFrame(dict(t=np.arange(len(a)),true=tr.astype(np.int64),a=a,tract=X['tract'].to_numpy()[tr])).with_columns(pl.Series('L',np.floor(a/M)*M+5000)); k=['lei','term','purpose','V']
    c=X.select(pl.col('xi').cast(pl.Int64),'tract','L',*k); u=t.join(c,on=['tract','L'],how='inner').with_columns(pl.lit(True).alias('use'))
    # records outside X (ratio missing or not usable): same cell, counted by lender, term, purpose, value bin
    g=['tract','L',*k]; o=allh.select(g).with_columns(pl.col('V').fill_null(-1.),pl.col('term').fill_null(-1.)).group_by(g).len().join(X.select(g).with_columns(pl.col('V').fill_null(-1.),pl.col('term').fill_null(-1.)).group_by(g).len().rename({'len':'n1'}),on=g,how='left').with_columns((pl.col('len')-pl.col('n1').fill_null(0)).alias('m')).filter(pl.col('m')>0)
    w=t.join(o.select(*g,'m'),on=['tract','L'],how='inner').with_columns(pl.lit(-1).cast(pl.Int64).alias('xi'),pl.lit(False).alias('use')); u=u.with_columns(pl.lit(1).cast(w['m'].dtype).alias('m'))
    c=['t','true','a','xi','lei','term','purpose','V','m','use']; return pl.concat([u.select(c),w.select(c)]).sort('t')
def score(X,TH,xi,a,ratio=True,price=None,ew=0.):
    """probability of the known amount for each candidate record; with price, of the amount given that price (up to a common factor)"""
    q=X[xi]; s=np.zeros(len(q)); cat=q['cat'].to_numpy()
    for c in (0,1):
        w=np.flatnonzero(cat==c)
        if len(w)==0: continue
        L,V,r,d=arrays(q[w]); rr,h=(r,half(d)) if ratio else both(L,V); P=K4(L,V,rr,h,TH[c],At=a[w],ew=ew); s[w]=np.nan_to_num(P[:,3]/P[:,2])
    return s
def outcome(n,t,own,s,m,floor=1e-3,out=None):
    """n targets; candidate rows: t target, own flag, s score, m multiplicity (records without a score get the floor). out: score mass of 'not in the file' per target.
    Returns k, win (ties split), confidence of the best candidate, share of the true record"""
    sc=np.where(s>=0,s,floor); K=np.bincount(t,m,n); S=np.bincount(t,sc*m,n)+(0 if out is None else out); mx=np.zeros(n); np.maximum.at(mx,t,sc); tie=np.bincount(t,m*(sc>=mx[t]*(1-1e-9)),n); ow=np.full(n,-1.); ow[t[own]]=sc[own]
    win=np.where(ow>=mx*(1-1e-9),1/np.maximum(tie,1),0.); return K,win,mx/np.maximum(S,1e-300)
def boot(v,g,rng,B=1000):
    """lender-clustered 95% interval of a mean"""
    g=np.unique(g,return_inverse=True)[1]; G=g.max()+1; a=np.bincount(g,v,G); n=np.bincount(g,minlength=G); b=rng.integers(0,G,(B,G)); return np.percentile(a[b].sum(1)/np.maximum(n[b].sum(1),1),[2.5,97.5]).tolist()
