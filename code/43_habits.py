"""Aggregates for the text and Figure fig:habits: learned amount endings against exact endings of FHLBank loans, pooled over the holdout years,
and calibration of the posterior on FHLBank loans. Reads theta_*, ext_* and the AMA files; writes shares per $500 step only."""
import json; from lib2 import *
HO=[2018,2019,2020,2021,2022,2024,2025]; a0=ama(); out={}
for c,n in ((0,'P'),(1,'R')):
    T=np.zeros(20); G=np.zeros(20); N=0; rest=[0,0]
    for Y in HO:
        e=np.rint(a0.filter((pl.col('ny')==Y)&(pl.col('mt')==0)&((pl.col('pu')==1)==(c==0))&(pl.col('A')>=25000))['A'].to_numpy()); b=np.floor(e/M)*M; k=np.array([cls(v) for v in b]); end=(e-b).astype(int); m=len(end)
        t=np.bincount(end,minlength=M)/m; sh=np.bincount(k,minlength=3)/m; g=(sh[:,None]*np.load(f'{R}/results/theta_{Y}_{c}.npz')['pL']).sum(0); T+=t[::500]*m; G+=g[::500]*m; N+=m
    out[n]=dict(n=N,true=(T/N).tolist(),learned=(G/N).tolist(),corr=float(np.corrcoef(T,G)[0,1]),rest_true=float(1-T.sum()/N),rest_learned=float(1-G.sum()/N))
    q={}
    for Y in HO:
        for lo,hi,m,p,h in json.load(open(f'{R}/results/ext_{Y}.json'))[CAT[c]]['calib']: q.setdefault(lo,[]).append((m,p,h))
    out[n]['calib']=[[lo,sum(v[0] for v in w),float(np.average([v[1] for v in w],weights=[v[0] for v in w])),float(np.average([v[2] for v in w],weights=[v[0] for v in w]))] for lo,w in q.items()]
json.dump(out,open(f'{R}/results/habits.json','w'),indent=1)
for n in out: print(n,out[n]['n'],round(out[n]['corr'],3),np.round(out[n]['true'],3),np.round(out[n]['learned'],3),out[n]['rest_true'],out[n]['rest_learned'])
