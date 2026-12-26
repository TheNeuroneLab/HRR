"""Stream one year's bulk file; keep originated, closed-end, forward, 1-4 unit loans; write compact parquet. Usage: 01_extract.py YEAR"""
import sys,os,subprocess,json,time; os.environ.setdefault('POLARS_MAX_THREADS','4')
import polars as pl,pyarrow as pa,pyarrow.csv as pc,pyarrow.parquet as pq
pa.set_cpu_count(4)
Y=int(sys.argv[1]); R=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); t0=time.time()
z=f'{R}/data/raw/{Y}_lar.zip'
hd=subprocess.run(f"unzip -p '{z}' 2>/dev/null | head -1",shell=True,capture_output=True,text=True).stdout.strip().split(',')
RC='loan_to_value_ratio' if 'loan_to_value_ratio' in hd else 'combined_loan_to_value_ratio'
cols=['lei','state_code','county_code','census_tract','conforming_loan_limit','action_taken','purchaser_type','loan_type','loan_purpose','lien_status','reverse_mortgage','open_end_line_of_credit','business_or_commercial_purpose','loan_amount',RC,'interest_rate','total_loan_costs','origination_charges','discount_points','lender_credits','loan_term','property_value','construction_method','occupancy_type','total_units','income']
p=subprocess.Popen(['unzip','-p',z],stdout=subprocess.PIPE,bufsize=1<<22)
rd=pc.open_csv(p.stdout,read_options=pc.ReadOptions(block_size=1<<25),convert_options=pc.ConvertOptions(include_columns=cols,column_types={c:pa.string() for c in cols}))
num=lambda c,a: pl.col(c).cast(pl.Float64,strict=False).alias(a)
i8=lambda c,a: pl.col(c).cast(pl.Int16,strict=False).fill_null(-1).alias(a)
s=lambda c,a: pl.col(c).fill_null('').alias(a)
W=None;n=0;k=0;flow={}
for b in rd:
    d=pl.from_arrow(b); n+=len(d)
    for name,e in [('originated',pl.col('action_taken')=='1'),('closed_end',pl.col('open_end_line_of_credit')!='1'),('forward',pl.col('reverse_mortgage')!='1'),('units1_4',pl.col('total_units').is_in(['1','2','3','4']))]:
        d=d.filter(e); flow[name]=flow.get(name,0)+len(d)
    o=d.select(s('lei','lei'),s('state_code','state'),s('county_code','county'),s('census_tract','tract'),s('conforming_loan_limit','clf'),i8('purchaser_type','purch'),i8('loan_type','type'),i8('loan_purpose','purpose'),i8('lien_status','lien'),i8('business_or_commercial_purpose','biz'),
      num('loan_amount','L'),num(RC,'r'),pl.col(RC).str.extract(r'^\d*\.(\d+)$',1).fill_null('').str.strip_chars_end('0').str.len_chars().cast(pl.Int8).alias('rd'),
      num('property_value','V'),num('interest_rate','rate'),num('total_loan_costs','costs'),num('origination_charges','orig'),num('discount_points','pts'),num('lender_credits','cred'),num('loan_term','term'),
      i8('construction_method','constr'),i8('occupancy_type','occ'),i8('total_units','units'),num('income','inc'))
    t=o.to_arrow()
    if W is None: W=pq.ParquetWriter(f'{R}/data/parquet/{Y}.tmp',t.schema,compression='zstd')
    W.write_table(t.cast(W.schema)); k+=len(o)
W.close(); assert p.wait()==0; os.rename(f'{R}/data/parquet/{Y}.tmp',f'{R}/data/parquet/{Y}.parquet')
json.dump(dict(year=Y,rows=n,kept=k,flow=flow),open(f'{R}/results/flow_{Y}.json','w')); print(Y,'rows',n,'kept',k,flow,round(time.time()-t0),'s',flush=True)
