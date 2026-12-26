"""Second publisher: Higher Level Learners in England 2024/25 (Department for Education). Counts are rounded to the nearest 5 'to preserve confidentiality', shares are computed from the exact counts and printed with one decimal.
Hidden: total N of a cell (region, level, type of learning) and the counts of its categories. Each breakdown (sex, age, ...) is attacked on its own; breakdowns of the same cell share N, so they check each other. No habits needed. Aggregates only."""
import json,glob,os,itertools; import polars as pl,numpy as np
R=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); KEY=['time_period','region_code','level','broad_type_of_learning','detailed_type_of_learning']; MS={'entrants':('number_of_entrants','percentage_of_entrants_by_characteristic'),'enrolments':('number_of_enrolments','percentage_of_all_enrolments_by_characteristic'),'qualifiers':('number_of_qualifiers','percentage_of_qualifiers_by_characteristic')}
files={'sex':('35d876fc','sex'),'age':('dd4779ef','age'),'mode':('aa518c27','mode_of_study'),'disability':('8a4e2ab3','disability_status'),'provider':('f660c51a','provider_category'),'aim':('625b403a','qualification_aim'),'deprivation':('dc4f754a','imd_quintile'),'entry level':('bf6b9851','level_on_entry')}
num=lambda c: pl.col(c).cast(pl.Float64,strict=False)
def solve(N0,n0,p):
    """candidates for N (published N0, base 5) consistent with every category: exact n in the bin of n0 whose share rounds to p"""
    ok=[]
    for N in range(max(1,int(N0)-2),int(N0)+3):
        cnt=[]
        for a,b in zip(n0,p):
            n=np.arange(max(0,int(a)-2),int(a)+3); n=n[n<=N]; s=100*n/N; k=n[np.abs(s-b)<=.05+1e-9]
            if len(k)==0: break
            cnt.append(k)
        else: ok.append((N,cnt))
    return ok
sol={}; out={}
for nm,(f,cat) in files.items():
    d=pl.read_csv(glob.glob(f'{R}/data/uk/{f}*.csv')[0],infer_schema=False,encoding='utf8-lossy')
    for ms,(cn,cp) in MS.items():
        x=d.select(*KEY,pl.col(cat).alias('c'),num(cn).alias('n'),num(cp).alias('p')); tot=x.filter(pl.col('c')=='Total').select(*KEY,pl.col('n').alias('N')); y=x.filter((pl.col('c')!='Total')&pl.col('p').is_not_null()&pl.col('n').is_not_null()).group_by(KEY).agg('n','p',pl.col('p').sum().alias('sp')); unk=x.filter((pl.col('c')!='Total')&pl.col('p').is_null()&(pl.col('n')>0)).select(KEY).unique()
        y=y.join(tot,on=KEY).join(unk,on=KEY,how='anti').filter((pl.col('N')>=25)&((pl.col('sp')-100).abs()<=.6)&(pl.col('n').list.len()>=2))
        for row in y.iter_rows(named=True): sol[(nm,ms)+tuple(row[k] for k in KEY)]=(row['N'],solve(row['N'],row['n'],row['p']),row['n'],row['p'])
def band(N): return next(b for b,h in (('25-50',50),('55-100',100),('105-250',250),('255-500',500),('505-1000',1000),('over 1000',1e12)) if N<=h)
S={}; cells={}
for k,(N,ok,n0,p) in sol.items():
    b=band(N); e=S.setdefault(b,dict(tables=0,none=0,unique=0,hid=0,zero=0,zero_pos=0,cells=0,cell_unique=0)); e['tables']+=1; e['none']+=not ok; e['unique']+=len(ok)==1
    if len(ok)==1:
        cells.setdefault(k[1:],{})[k[0]]=ok[0][0]
        for a,c in zip(n0,ok[0][1]): e['cells']+=1; e['cell_unique']+=len(c)==1
    for a,s in zip(n0,p):
        if a==0: e['zero']+=1; e['zero_pos']+=s>0
agree={}
for k,v in cells.items():
    N=5*round(np.median(list(v.values()))/5); b=band(max(N,25))
    for x,y in itertools.combinations(v.values(),2): a=agree.setdefault(b,[0,0]); a[0]+=1; a[1]+=x==y
for b in S: S[b]['pairs'],S[b]['agree']=agree.get(b,[0,0])
T={k:sum(e[k] for e in S.values()) for k in next(iter(S.values()))}; out=dict(bands=S,total=T); json.dump(out,open(f'{R}/results/uk.json','w'),indent=1)
for b in ('25-50','55-100','105-250','255-500','505-1000','over 1000'):
    e=S[b]; print(b,e['tables'],'impossible %.3f unique %.3f | category exact %.3f | pairs %d agree %.3f | published 0 with positive share %d of %d'%(e['none']/e['tables'],e['unique']/e['tables'],e['cell_unique']/max(e['cells'],1),e['pairs'],e['agree']/max(e['pairs'],1),e['zero_pos'],e['zero']))
print(T)
