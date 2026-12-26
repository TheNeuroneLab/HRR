"""The loan may be missing from the file: is the gain from the ratio empirical? Vary the assumed plausibility q of the known amount for an absent loan and the threshold, and give precision and coverage of both attackers, with and without the lender. Usage: 56_open.py YEAR threads
Three choices of q, each multiplied by g: "cell", mean no-ratio score of the target's own candidates (the earlier choice; for the no-ratio attacker g then never changes the order of the trials); "prior", mean no-ratio score of the known amount over 40 random records of the same amount bin in the whole country; "const", one value for all targets. A trial draws a target that is absent with probability pi0; the attacker names the best record if its confidence passes the threshold."""
import sys,json; from lib7 import *
Y=int(sys.argv[1]); nb.set_num_threads(int(sys.argv[2])); rng=np.random.default_rng(Y+56); X,allh,src=targets(Y,rng,100); tr,a=src['fhlb']; TH=[theta(Y,c) for c in (0,1)]; out=dict(year=Y)
if len(a)>12000: i=np.sort(rng.choice(len(a),12000,False)); tr,a=tr[i],a[i]
p=pairs(X,allh,tr,a); n=len(a); t=p['t'].to_numpy(); xi=p['xi'].to_numpy(); own=xi==p['true'].to_numpy(); u=np.flatnonzero(p['use'].to_numpy()); m=p['m'].to_numpy().astype(float); aa=p['a'].to_numpy(); s1=np.full(len(p),1e-3); s0=s1.copy(); s1[u]=score(X,TH,xi[u],aa[u]); s0[u]=score(X,TH,xi[u],aa[u],ratio=False); same=(p['lei'].to_numpy()==X['lei'].to_numpy()[tr][t])|own; base=np.bincount(t,m,n)>=2
Lx=X['L'].to_numpy(); od_=np.argsort(Lx,kind='stable'); Ls=Lx[od_]; La=np.floor(a/M)*M+5000; lo,hi=np.searchsorted(Ls,La),np.searchsorted(Ls,La,'right'); ri=od_[(lo[:,None]+(rng.random((n,40))*(hi-lo)[:,None]).astype(int)).ravel()]; qp=score(X,TH,ri,np.repeat(a,40),ratio=False).reshape(n,40).mean(1); qp=np.where(qp>0,qp,1e-4); qc=np.full(n,np.median(qp))
def side(f,s,absent):
    tt,ss,mm,oo=t[f],s[f].copy(),m[f],own[f]
    if absent: k=~oo; tt,ss,mm,oo=tt[k],ss[k],mm[k],oo[k]
    S=np.bincount(tt,ss*mm,n); mx=np.zeros(n); np.maximum.at(mx,tt,ss); K=np.bincount(tt,mm,n); q0=np.bincount(tt,s0[f][~own[f]]*mm if absent else s0[f]*mm,n)/np.maximum(K,1); ow=np.full(n,-1.); ow[tt[oo]]=ss[oo]; tie=np.maximum(np.bincount(tt,mm*(ss>=mx[tt]*(1-1e-9)),n),1); return S,mx,K,np.where(q0>0,q0,1e-4),np.where(ow>=mx*(1-1e-9),1/tie,0.)*(not absent)
VQ=('cell','prior','const'); G=(.1,.5,1.,2.,10.); H=(.5,.7,.9,.95); COV=(.05,.1,.2,.3,.4,.5,.6,.7,.8,.9)
for kn,f in (('tract',np.ones(len(p),bool)),('tract+lender',same)):
    o={}
    for kind,s in (('ratio',s1),('noratio',s0)):
        P,Q=side(f,s,False),side(f,s,True)
        for pi in (.1,.25):
            od=pi/(1-pi); e=dict(grid={},curve={})
            for vq,g in [(v,g) for v in VQ for g in G]:
                qP,qQ=(P[3],Q[3]) if vq=='cell' else (qp,qp) if vq=='prior' else (qc,qc)
                cp=P[1]/np.maximum(P[0]+P[2]*qP*g*od,1e-300); cq=np.where(Q[2]>0,Q[1]/np.maximum(Q[0]+Q[2]*qQ*g*od,1e-300),0.); b=base
                for h in H:
                    nm_=(1-pi)*(cp[b]>=h).mean()+pi*(cq[b]>=h).mean(); rt=(1-pi)*(P[4]*(cp>=h))[b].mean(); e['grid'][f'{vq}|{g}|{h}']=[float(rt/(1-pi)),float(rt/nm_) if nm_>0 else None]     # coverage of present loans that are named correctly, precision
                # threshold-free: name the most confident trials
                w=np.r_[np.full(b.sum(),(1-pi)/b.sum()),np.full(b.sum(),pi/b.sum())]; z=np.r_[cp[b],cq[b]]; r_=np.r_[P[4][b],np.zeros(b.sum())]; od_=np.lexsort((rng.random(len(z)),-z)); cw=np.cumsum(w[od_]); cr=np.cumsum((w*r_)[od_]); e['curve'][f'{vq}|{g}']=[float(np.interp(c,cw,cr)/c) for c in COV]
            o[f'{kind}|{pi}']=e
    o['alone']=float((np.bincount(t[f],m[f],n)[base]==1).mean()); out[kn]=o
out['n']=int(base.sum()); out['cov']=COV; json.dump(out,open(f'{R}/results/open2_{Y}.json','w'),indent=1)
for kn in ('tract','tract+lender'):
    for pi in (.1,.25):
        for kind in ('ratio','noratio'):
            c=out[kn][f'{kind}|{pi}']['curve']; print(Y,kn,pi,kind,{v:np.round(c[f'{v}|1.0'],2).tolist() for v in VQ},'BEST',[max((round(c[k][i],3),k) for k in c) for i in (1,2,5,8)],flush=True)
