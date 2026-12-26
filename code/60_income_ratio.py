"""A second published pair: borrower income rounded to $1,000 beside income / area median with four decimals (Enterprise file). Is the ratio computed from the rounded or from the exact income? Usage: 60_income_ratio.py YEAR EVERY"""
import sys,subprocess,io,json,os; import polars as pl,numpy as np
Y,K=int(sys.argv[1]),int(sys.argv[2]); R=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); z=f'{R}/data/pudb/ent/{Y}.zip'; out=[]
for n in subprocess.run(['unzip','-Z1',z],capture_output=True,text=True).stdout.split('\n'):
    if 'sf_ctf' in n:
        d=pl.read_csv(subprocess.run(['unzip','-p',z,n],capture_output=True).stdout,columns=['income_annual','ami_hud','income_ratio'],infer_schema=False).select('income_annual','ami_hud','income_ratio')
    elif f'sf{Y}c_loans' in n:
        p=subprocess.Popen(['unzip','-p',z,n],stdout=subprocess.PIPE); a=subprocess.run(['awk',f'NR%{K}==0{{print $11","$12","$13}}'],stdin=p.stdout,capture_output=True).stdout; d=pl.read_csv(io.BytesIO(a),has_header=False,new_columns=['income_annual','ami_hud','income_ratio'],infer_schema=False)
    else: continue
    d=d.with_columns([pl.col(c).cast(pl.Float64,strict=False) for c in d.columns]).drop_nulls().filter((pl.col('income_ratio')>0)&(pl.col('income_ratio')<50)&(pl.col('ami_hud')<900000)&(pl.col('income_annual')<9e8)); i,a,r=[d[c].to_numpy() for c in d.columns]; f=np.abs(np.round(i/a,4)-r)<1.01e-4; ex=np.abs(r*a-i)<=500+a*5e-5
    out.append((n,len(d),'from rounded',f.mean(),'consistent with exact in bin',ex.mean(),'income thousands',(i%1000==0).mean())); print(Y,out[-1],flush=True); print(d.head(4).rows())
