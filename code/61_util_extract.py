"""Applications for the usefulness tests: conventional first liens on site-built 1-4 unit homes, originated or denied, with race, ethnicity, DTI, age. Usage: 61_util_extract.py YEAR"""
import sys,os,subprocess,time; os.environ.setdefault('POLARS_MAX_THREADS','3')
import polars as pl,pyarrow as pa,pyarrow.csv as pc,pyarrow.parquet as pq
pa.set_cpu_count(3); Y=int(sys.argv[1]); R=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); t0=time.time(); z=f'{R}/data/raw/{Y}_lar.zip'
hd=subprocess.run(f"unzip -p '{z}' 2>/dev/null | head -1",shell=True,capture_output=True,text=True).stdout.strip().split(','); RC='loan_to_value_ratio' if 'loan_to_value_ratio' in hd else 'combined_loan_to_value_ratio'
C=dict(lei='lei',county_code='county',action_taken='act',loan_type='type',loan_purpose='purpose',lien_status='lien',reverse_mortgage='rev',open_end_line_of_credit='oe',business_or_commercial_purpose='biz',loan_amount='L',interest_rate='rate',rate_spread='spread',discount_points='pts',origination_charges='orig',lender_credits='cred',total_loan_costs='costs',loan_term='term',property_value='V',construction_method='constr',occupancy_type='occ',total_units='units',income='inc',debt_to_income_ratio='dti',derived_race='race',derived_ethnicity='eth',applicant_age='age',derived_sex='sex',balloon_payment='bal',interest_only_payment='io',negative_amortization='na',prepayment_penalty_term='ppt'); C[RC]='r'
p=subprocess.Popen(['unzip','-p',z],stdout=subprocess.PIPE,bufsize=1<<22); rd=pc.open_csv(p.stdout,read_options=pc.ReadOptions(block_size=1<<25),convert_options=pc.ConvertOptions(include_columns=list(C),column_types={c:pa.string() for c in C})); W=None; k=0
num=['L','r','V','rate','spread','pts','orig','cred','costs','term','inc']; cat=['race','eth','age','sex','dti']
for b in rd:
    d=pl.from_arrow(b).rename(C).filter(pl.col('act').is_in(['1','3'])&(pl.col('type')=='1')&(pl.col('lien')=='1')&(pl.col('rev')!='1')&(pl.col('oe')!='1')&(pl.col('biz')!='1')&(pl.col('constr')=='1')&pl.col('units').is_in(['1','2','3','4']))
    d=d.select('lei','county',pl.col('act').cast(pl.Int8),pl.col('purpose').cast(pl.Int16,strict=False),pl.col('occ').cast(pl.Int8,strict=False),pl.col('units').cast(pl.Int8),*[pl.col(c).cast(pl.Float64,strict=False).cast(pl.Float64 if c in('r','pts','orig','cred','costs') else pl.Float32) for c in num],*[pl.col(c).fill_null('') for c in cat],((pl.col('bal')=='1')|(pl.col('io')=='1')|(pl.col('na')=='1')).alias('odd'))
    t=d.to_arrow(); 
    if W is None: W=pq.ParquetWriter(f'{R}/data/util/{Y}.tmp',t.schema,compression='zstd')
    W.write_table(t.cast(W.schema)); k+=len(d)
W.close(); assert p.wait()==0; os.rename(f'{R}/data/util/{Y}.tmp',f'{R}/data/util/{Y}.parquet'); print(Y,k,round(time.time()-t0),'s',flush=True)
