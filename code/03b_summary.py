import json,os,numpy as np
R=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); ENDS=dict(zip(range(2018,2026),(3100,4350,400,8250,7200,6200,6550,6500)))
P={}
for y in range(2018,2026):
    f=f'{R}/results/confirm_{y}.json'
    if not os.path.exists(f): continue
    j=json.load(open(f))
    for c in ('conv_purchase','conv_refi'):
        o=j[c]; t=o['calib'][-1]; s=o['sample']; print(y,c[5:9],'n %8d truth %6d (lenders %3d) exact %.3f post %.3f mode %.3f naive %.3f mid %.3f | MAE %4.0f naive %4.0f mid %4.0f | top %.2f->%.3f | sample >=.5 %.2f >=.9 %.2f >=.97 %.2f'%(o['n'],o['truth_n'],o['menu_lenders'],o['exact'],o['post'],o['mode'],o['naive'],o['midpoint'],o['mae'],o['mae_naive'],o['mae_mid'],t['post'],t['acc'],s['ge50'],s['ge90'],s['ge97']))
        print('     calib',[(round(q['post'],2),round(q['acc'],2)) for q in o['calib']],'| h3 fit/placebo',[(round(q['fit'],2),round(q['placebo'],2)) for q in o['h3']],'| by d',{k:round(v[1],2) for k,v in o['by_d'].items()},'| by den',[(q[0],round(q[3],2)) for q in o['by_den']])
    b=j['limit_bin']; print('     limit bin n %d flag %.3f post %.3f AUC %.3f acc %.3f'%(b['n'],b['flag_C'],b['post_C'],b['auc'],b['acc']),{k:round(v,4) for k,v in b['eq_share'].items()})
    P[y]=np.mean([np.load(f'{R}/results/theta_{y}_{c}.npz')['pL'][2] for c in (0,1)],0)
ys=sorted(P); e=np.arange(0,10000,50)
for y in ys:
    x=P[y][e]-np.mean([P[z][e] for z in ys if z!=y],0); o=np.argsort(-x)[:3]; print('H5',y,'predicted',ENDS[y],'top endings',[(int(e[k]),round(float(x[k]),4)) for k in o],'HIT' if e[o[0]]==ENDS[y] else 'miss')
