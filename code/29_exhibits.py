"""Writes every table, figure and number of the paper from results/ to exhibits/. Needs only numpy. Usage: 29_exhibits.py"""
import importlib.util,os,io,json,contextlib
R=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sp=importlib.util.spec_from_file_location('ex4',R+'/code/26_exhibits4.py'); m=importlib.util.module_from_spec(sp)
with contextlib.redirect_stdout(io.StringIO()): sp.loader.exec_module(m)
os.makedirs(R+'/exhibits',exist_ok=True); num={}; n=0
for k,v in sorted(m.K.items()):
    if isinstance(v,str) and '\\begin{' in v: open(f'{R}/exhibits/{k}.tex','w').write(v+'\n'); n+=1
    else: num[k]=v
json.dump(num,open(R+'/exhibits/numbers.json','w'),indent=1,default=str); print(n,'tables and figures,',len(num),'numbers')
