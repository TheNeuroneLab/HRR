"""Matching rule for FHLBank loans in HMDA, developed on 2023 notes only. The amount is never a key; the share of matches whose exact amount lies in the HMDA bin is an independent check."""
import sys,itertools; from core import *
import importlib; ama=importlib.import_module('30_ama_match').ama
Y=2023; a=ama().filter((pl.col('ny')==Y)&(pl.col('mt')==0)).unique(subset=['tract','rate','term','A','ltv','pu']).with_row_index('id')
h=pl.read_parquet(f'{R}/data/parquet/{Y}.parquet').filter((pl.col('lien')==1)&(pl.col('type')==1)).with_columns(pl.col('rate').round(3)).with_row_index('hid')
print('ama',len(a),'purpose',a['pu'].value_counts().rows(),'occ',a['occ'].value_counts().rows()); print('hmda purpose',h['purpose'].value_counts().rows(),'occ',h['occ'].value_counts().rows())
m=a.join(h.select('hid','tract','rate','term','purch','L','V','r','purpose','occ','units'),on=['tract','rate','term'],how='inner',suffix='_h')
m=m.with_columns((((pl.col('A')-pl.col('L')).abs()<=5000)).alias('inb'),(pl.col('r')-pl.col('ltv')).alias('dr'),((pl.col('pu')==1)==(pl.col('purpose')==1)).alias('pp'),((pl.col('occ')==1)==(pl.col('occ_h')==1)).alias('oo'))
print('pairs',len(m),'in bin',m['inb'].mean()); g=m.filter('inb'); print('in-bin pairs: purch',g['purch'].value_counts(sort=True).head(8).rows(),'purpose agree',g['pp'].mean(),'occ agree',g['oo'].mean()); print(g['dr'].describe()); print('dr quantiles',[round(g['dr'].quantile(q),2) for q in (.02,.1,.25,.5,.75,.9,.98)])
for nm,f in {'base':pl.lit(True),'pp':pl.col('pp'),'pp+occ':pl.col('pp')&pl.col('oo'),'pp+occ+ltv1':pl.col('pp')&pl.col('oo')&(pl.col('dr').abs()<=1),'..+purch 0/8/9':pl.col('pp')&pl.col('oo')&(pl.col('dr').abs()<=1)&pl.col('purch').is_in([0,8,9]),'..+purch 9':pl.col('pp')&pl.col('oo')&(pl.col('dr').abs()<=1)&(pl.col('purch')==9)}.items():
    q=m.filter(f); u=q.filter((pl.len().over('id')==1)&(pl.len().over('hid')==1)); print(nm,'pairs',len(q),'1:1',len(u),'in bin',round(u['inb'].mean(),4),'near-miss (one bin off)',round(((u['A']-u['L']).abs()<=15000).mean(),4))
