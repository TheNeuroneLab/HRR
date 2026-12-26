"""Record search with stronger outside knowledge: tract and amount, then lender, purchase price, term, purpose. Each step with and without the ratio. Usage: 52_attackers.py YEAR threads"""
import sys,json,time; from lib7 import *
Y=int(sys.argv[1]); nb.set_num_threads(int(sys.argv[2])); t0=time.time(); rng=np.random.default_rng(Y+52); X,allh,src=targets(Y,rng); TH=[theta(Y,c) for c in (0,1)]; out=dict(year=Y)
for nm,(tr,a) in src.items():
    p=pairs(X,allh,tr,a); n=len(a); t=p['t'].to_numpy(); xi=p['xi'].to_numpy(); own=xi==p['true'].to_numpy(); use=p['use'].to_numpy(); m=p['m'].to_numpy().astype(float); aa=p['a'].to_numpy(); T=X[tr]; g=lambda c: T[c].to_numpy()[t]
    s1=np.full(len(p),-1.); s0=s1.copy(); u=np.flatnonzero(use); s1[u]=score(X,TH,xi[u],aa[u]); s0[u]=score(X,TH,xi[u],aa[u],ratio=False)
    # purchase price: the value reported for the true record, known from amount and ratio to within a few dollars; deeds or sale records give it for purchases only
    price=100*a/T['r'].to_numpy(); pur=(T['purpose'].to_numpy()==1); pt=price[t]; V=p['V'].to_numpy(); rr=np.where(use,X['r'].to_numpy()[np.maximum(xi,0)],0.); dd=np.where(use,X['d'].to_numpy()[np.maximum(xi,0)],0); tol=.5*10.0**-dd.astype(float)*(1+1e-6)+100*aa/pt**2*100+1e-4   # price known to $100
    same=p['lei'].to_numpy()==g('lei'); vb=np.abs(V-pt)<=5000+100; fit=np.abs(rr-100*aa/pt)<=tol; term=p['term'].to_numpy()==g('term'); purp=(p['purpose'].to_numpy()==1)==(g('purpose')==1); fin=pur[t]
    steps={'tract+amount':np.ones(len(p),bool)}; steps['+lender']=same; steps['+price']=same&(vb|~fin); steps['+term']=steps['+price']&term; steps['+purpose']=steps['+term']&purp; steps['+term, no price']=same&term&purp; steps['no lender: price,term,purpose']=(vb|~fin)&term&purp
    o={}; base=np.bincount(t,m,n)>=2; o['n']=int(base.sum()); lei=T['lei'].to_numpy()
    for k,f in steps.items():
        f=f|own; e={}; pr='price' in k and 'no price' not in k or k in('+term','+purpose')
        for kind,s in (('ratio',s1),('noratio',s0)):
            z=s.copy()
            if pr:   # with the price known, a record fits or does not; the no-ratio attacker is left with the candidates of the value bin
                q=fin&use
                z[q]=np.where(fit[q],1.,1e-3) if kind=='ratio' else 1.
            K,w,cf=outcome(n,t[f],own[f],z[f],m[f]); sh=base&(K>=2); d=lambda b: dict(n=int(b.sum()),right=float(w[b].mean()),ci=boot(w[b],lei[b],rng),sure=float((cf[b]>=.9).mean()),right_sure=float(w[b&(cf>=.9)].mean()) if (b&(cf>=.9)).any() else None)
            e[kind]=d(base); e[kind+'_crowd']=d(sh) if sh.sum()>=50 else None; e[kind+'_purchase']=d(base&pur); e[kind+'_refi']=d(base&~pur)
        e['alone']=float((K[base]==1).mean()); e['chance']=float((1/K[base]).mean()); e['kmed']=float(np.median(K[base])); o[k]=e
    out[nm]=o
json.dump(out,open(f'{R}/results/att_{Y}.json','w'),indent=1)
for nm in src:
    print(Y,nm,out[nm]['n'])
    for k,e in out[nm].items():
        if k!='n': print('  %-32s alone %.2f chance %.2f | ratio %.3f sure %.3f (%s) | none %.3f sure %.3f | crowd n=%s ratio %s none %s'%(k,e['alone'],e['chance'],e['ratio']['right'],e['ratio']['sure'],e['ratio']['right_sure'] and round(e['ratio']['right_sure'],3),e['noratio']['right'],e['noratio']['sure'],e['ratio_crowd'] and e['ratio_crowd']['n'],e['ratio_crowd'] and round(e['ratio_crowd']['right'],3),e['noratio_crowd'] and round(e['noratio_crowd']['right'],3)))
print(round(time.time()-t0),'s',flush=True)
