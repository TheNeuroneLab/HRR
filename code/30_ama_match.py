"""External truth: FHLBank Acquired Member Assets file (exact note amounts), matched to HMDA records WITHOUT the amount. First look: coverage and uniqueness."""
import sys; from core import *
def ama():
    out=[]
    for y in range(2018,2026):
        d=pl.read_csv(f'{R}/data/pudb/ama/{y}.csv',infer_schema=False,encoding='utf8-lossy',truncate_ragged_lines=True); d=d.rename({c:c.strip().lstrip('\ufeff') for c in d.columns})
        ren=dict(FIPSStateCode='FIPSStateNumericCode',Tract='CensusTractIdentifier',MortDate='NoteDate',AcquDate='LoanAcquisitionDate',Purpose='LoanPurposeType',FedGuar='MortgageType',Term='ScheduledTotalPaymentCount',Rate='NoteRatePercent',Amount='NoteAmount',LTV='LTVRatioPercent',NumUnits='PropertyUnitCount',Occup='PropertyUsageType',LoanAcquistionDate='LoanAcquisitionDate')
        d=d.rename({k:v for k,v in ren.items() if k in d.columns})
        f=lambda c: pl.col(c).cast(pl.Float64,strict=False)
        e=d.select(pl.lit(y).alias('file'),pl.col('FIPSStateNumericCode').str.strip_chars().str.zfill(2).alias('st'),pl.col('FIPSCountyCode').str.strip_chars().str.zfill(3).alias('co'),(f('CensusTractIdentifier')*100).round(0).cast(pl.Int64).cast(pl.Utf8).str.zfill(6).alias('tr'),f('NoteDate').alias('ny'),f('LoanPurposeType').alias('pu'),f('MortgageType').alias('mt'),f('ScheduledTotalPaymentCount').alias('term'),f('NoteRatePercent').alias('rate'),f('NoteAmount').alias('A'),f('LTVRatioPercent').alias('ltv'),f('PropertyUnitCount').alias('units'),f('PropertyUsageType').alias('occ'))
        if y==2018: e=e.with_columns(pl.col('rate')*100,pl.col('ltv')*100)
        out.append(e)
    return pl.concat(out).with_columns(pl.col('rate').round(3),(pl.col('st')+pl.col('co')+pl.col('tr')).alias('tract'))
if __name__=='__main__':
    a=ama(); print(a.describe()); print(a.group_by('file').agg(pl.len(),(pl.col('A')%1000==0).mean().alias('k1000'),(pl.col('A')%10000==0).mean().alias('k10000'),(pl.col('ltv')%1!=0).mean().alias('ltvdec'),(pl.col('mt')==0).mean().alias('conv')).sort('file'))
    for y in (2021,2023): 
        h=pl.read_parquet(f'{R}/data/parquet/{y}.parquet').filter((pl.col('lien')==1)); q=a.filter(pl.col('ny')==y); print(y,len(q),'purch codes',h['purch'].value_counts(sort=True).head(12).rows())
        k=h.with_columns(pl.col('rate').round(3)).group_by('tract','rate','term').len().rename({'len':'k'}); m=q.join(k,on=['tract','rate','term'],how='left'); print('matched any',m['k'].is_not_null().mean(),'unique',(m['k']==1).mean(), 'tract in file',q['tract'].is_in(h['tract'].unique().to_list()).mean())
