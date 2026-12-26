import pandas as pd,zipfile,re,os,xml.etree.ElementTree as ET
R=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))+'/data/limits'; out=[]
def xlsx(p):
    z=zipfile.ZipFile(p); ns={'a':'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
    ss=[''.join(t.text or '' for t in s.iter('{%s}t'%ns['a'])) for s in ET.fromstring(z.read('xl/sharedStrings.xml')).findall('a:si',ns)]
    sh=sorted(n for n in z.namelist() if re.match(r'xl/worksheets/sheet\d+\.xml',n))[0]; rows=[]
    for r in ET.fromstring(z.read(sh)).iter('{%s}row'%ns['a']):
        rows.append([(lambda v,t: ss[int(v)] if t=='s' else v)(c.find('a:v',ns).text,c.get('t')) if c.find('a:v',ns) is not None else '' for c in r.findall('a:c',ns)])
    return rows
for y in range(2018,2026):
    p=[f'{R}/cll{y}.{e}' for e in ('csv','xlsx','bin') if os.path.exists(f'{R}/cll{y}.{e}')][0]
    rows=pd.read_csv(p,header=None,dtype=str).values.tolist() if p.endswith('csv') else xlsx(p)
    for r in rows:
        r=[str(x) for x in r]
        if r[0].strip().isdigit() and len(r)>=6:
            nums=[int(float(re.sub('[^0-9.]','',x))) for x in r[-4:]]
            out.append((y,r[0].zfill(2)+r[1].zfill(3),nums[0]))
d=pd.DataFrame(out,columns=['year','county','lim1']); d.to_csv(R+'/limits.csv',index=False); print(d.groupby('year').lim1.agg(['size','min','max',lambda x:(x==x.min()).mean()]))
