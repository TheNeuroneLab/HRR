"""FHFA Enterprise single-family census tract file -> parquet (fields used only; every k-th line of the large text files). Usage: 40_ent_extract.py YEAR K"""
import sys,subprocess,os,io; import polars as pl
Y=int(sys.argv[1]); K=int(sys.argv[2]); R=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); z=f'{R}/data/pudb/ent/{Y}.zip'
use=['enterprise','state_fips','county_fips','tract_fips','purpose_ctf','fed_guarantee_ctf','ltv','same_year_acq','term_orig','units_num','rate_orig','upb_orig','points','property_value']; txt=[1,3,5,6,15,16,42,43,44,45,46,47,54,57]
out=[]
for n in subprocess.run(['unzip','-Z1',z],capture_output=True,text=True).stdout.split('\n'):
    if 'sf_ctf' in n: d=pl.read_csv(subprocess.run(['unzip','-p',z,n],capture_output=True).stdout,columns=use,infer_schema=False).select(use)
    elif f'sf{Y}c_loans' in n:
        p=subprocess.Popen(['unzip','-p',z,n],stdout=subprocess.PIPE); a=subprocess.run(['awk',f'NR%{K}==0&&NF==64{{print '+'","'.join(f'${i}' for i in txt)+'}'],stdin=p.stdout,capture_output=True).stdout; d=pl.read_csv(io.BytesIO(a),has_header=False,new_columns=use,infer_schema=False)
    else: continue
    out.append(d); print(Y,n,len(d))
num=[c for c in use if 'fips' not in c]
d=pl.concat(out).with_columns(pl.col('ltv').str.extract(r'\.(\d+)$',1).fill_null('').str.strip_chars_end('0').str.len_chars().alias('rd')).with_columns([pl.col(c).cast(pl.Float64,strict=False) for c in num]).with_columns((pl.col('state_fips').str.zfill(2)+pl.col('county_fips').str.zfill(3)+pl.col('tract_fips').str.zfill(6)).alias('tract'),pl.when(pl.col('points')<999999).then(pl.col('points')).alias('points'))
d.write_parquet(f'{R}/data/pudb/ent/{Y}.parquet'); print(d.group_by('enterprise').agg(pl.len(),(pl.col('rd')==0).mean().alias('whole'),(pl.col('rd')>=2).mean().alias('d2'),(pl.col('points')>0).mean().alias('pts'),pl.col('points').median().alias('med'),pl.col('points').quantile(.1).alias('q10')).rows())
