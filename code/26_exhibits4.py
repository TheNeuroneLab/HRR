"""Stage-7 numbers, tables and figures (reviewer round). Extends 23_exhibits3.py. Exhibits named A_* belong to the online appendix."""
import importlib.util,os,io,contextlib,numpy as np
R=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sp=importlib.util.spec_from_file_location('ex3b',R+'/code/23_exhibits3.py'); x3=importlib.util.module_from_spec(sp)
with contextlib.redirect_stdout(io.StringIO()): sp.loader.exec_module(x3)
K=x3.K; J,pc,table,fig,co,YS,HO,P,F,rg,C2,recap,reno,line,two,e=[getattr(x3,k) for k in 'J pc table fig co YS HO P F rg C2 recap reno line two e'.split()]; MISS=x3.MISS; con=x3.con
AT,SL,RA,OQ,SU,SP,AD,US={},{},{},{},{},{},{},{}
for d,n in ((AT,'att'),(SL,'sl'),(RA,'rall'),(OQ,'open2'),(SU,'sup'),(SP,'sup58'),(AD,'adapt'),(US,'useful')): d.update({y:J(f'{n}_{y}') for y in YS})
UK=J('uk'); m=x3.m if hasattr(x3,'m') else e.m; B1,B2='riskblue','riskred'; r_=lambda v,d=0: (lambda a,b: a if a==b else f'{a}--{b}')(pc(min(v),d),pc(max(v),d))
# ---- quick errors: straight strips in the schematic; legends off the data
s=K['FSCHEM']; i=s.index('\\addplot[draw=none,fill=riskblue,fill opacity=0.1'); j=s.index('\\addplot[only marks,mark=*,mark size=0.35pt'); q=''
for lo,hi,op in ((78.5,79.5,.10),(79.15,79.25,.28)): q+=f"\\addplot[draw=none,fill=riskblue,fill opacity={op},area legend] coordinates {{{co([(410,4.10*hi),(420,4.20*hi),(420,4.20*lo),(410,4.10*lo)])}}} -- cycle;\n"
K['FSCHEM']=s[:i]+q+s[j:]
def leg(k,panel,pos):  # legend below the panels
    v=K[k]; p=v.split('\\nextgroupplot['); assert v.count('\\nextgroupplot[')==2; import re; p[panel]=re.sub(r'legend pos=[a-z ]+',pos,p[panel],count=1); K[k]='\\nextgroupplot['.join(p)
LB='legend style={at={(0.5,-0.32)},anchor=north,legend columns=%d}'
for k,c1,c2 in (('FSYN',2,2),('FCAL',2,2),('FRULE',2,2)):
    for p,c in ((1,c1),(2,c2)):
        if 'legend pos=' in K[k].split('\\nextgroupplot[')[p]: leg(k,p,LB%c)
recap('FRULE','Choosing the step of the published ratio, averages over four years. Panel (a) shows recovery of certified amounts from the ratio, panel (b) the mean absolute error added to the ratio. Here the ratio is rounded to the nearest step. Rounding up, as in Table~\\ref{tab:defence}, gives larger errors at the same step.','fig:rules')
K['FREID']=K['FREID'].replace('Re-identification of FHLBank loans from tract','Record matching for FHLBank loans from tract'); assert 'e-identif' not in K['FREID']
# ---- certified sample sizes: holdout only
n_=lambda ys: f"{sum(sum(e.X[y][c]['n'] for c in (P,F)) for y in ys):,}".replace(',','{,}'); K['XNH']=n_(HO); assert n_(YS)==K['XN'],(n_(YS),K['XN'])
v=K['TEXT']; i=v.index('$^*$Development year.',v.index('\\tnote{')); K['TEXT']=v[:i]+'Some matches in the bin, about 1{,}000 over all years, are left out because they miss a rule of the HMDA sample, mostly because their ratio cannot come from the two bins. '+v[i:]
# ---- H7 for both categories
g7=lambda y,c: con[y][c]['by_d']['3'][1]-con[y][c]['by_d']['2'][1]; K['H7P']=str(sum(g7(y,P)>=.02 for y in HO)); K['H7PW']=dict(zip('4567',('four','five','six','seven')))[K['H7P']]; assert all(g7(y,F)>.1 for y in HO); print('H7 purchases, 3 minus 2 decimals',{y:round(100*g7(y,P),1) for y in YS})
# ---- stronger record search
ST=(('tract+amount','Tract and amount'),('+lender','+ lender'),('+price','+ purchase price'),('+purpose','+ term and purpose')); rows=[]
for k,l in ST:
    f=lambda a,b='right',s='fhlb': [AT[y][s][k][a][b] for y in HO]; al=[AT[y]['fhlb'][k]['alone'] for y in HO]; G=[a-b for a,b in zip(f('ratio'),f('noratio'))]; cr=[(AT[y]['fhlb'][k]['ratio_crowd'],AT[y]['fhlb'][k]['noratio_crowd']) for y in HO]; cr=[(a['right'],b['right']) for a,b in cr if a]; assert min(G)>0,(k,G)
    rows.append(f"{l} & {r_(al)} & {r_(f('noratio'))} & {r_(f('ratio'))} & {r_(G,1)} & {r_([b for _,b in cr])} & {r_([a for a,_ in cr])} & {r_(f('noratio',s='cert'))} & {r_(f('ratio',s='cert'))} \\\\"); u={'tract+amount':'A','+lender':'L','+price':'C','+purpose':'T'}[k]
    rg('SR'+u,f('ratio')); rg('SN'+u,f('noratio')); rg('SG'+u,G,1); rg('SA'+u,al); rg('SCR'+u,[a for a,_ in cr]); rg('SCN'+u,[b for _,b in cr])
    if u=='L': assert min(a-b for a,b in cr)>0; rg('SGCL',[a-b for a,b in cr]); K['SGL2020']=pc(G[HO.index(2020)],1)
table('TSTEP','Finding the record of a known loan when the adversary learns more.','tab:steps','@{}lcccccccc@{}',r'& & \multicolumn{3}{c}{All targets} & \multicolumn{2}{c}{Still in a crowd} & \multicolumn{2}{c}{Certified loans} \\'+'\n'+r'\cmidrule(lr){3-5}\cmidrule(lr){6-7}\cmidrule(l){8-9}'+'\n'+r'Adversary knows & Alone & No ratio & Ratio & Gain & No ratio & Ratio & No ratio & Ratio \\',rows,'Per cent of loans that share their tract and bin, range over the seven holdout years; the first seven columns use FHLBank loans. Each row adds to the one above. ``Alone\'\': only one record fits the fields known. ``Gain\'\' is the difference in points within a year. ``Still in a crowd\'\': targets for which at least two records fit. The price is the value implied by amount and ratio, for purchases only. Rates in the first row are one to two points below Table~\\ref{tab:reid}, because records without a usable ratio can be named here too.',size='\\scriptsize',sep='3.5pt')
# ---- missing targets: precision at coverage, no-ratio attacker with its best q at each coverage
CV=OQ[2023]['cov']; cur=lambda y,w,k,p,b: [max(OQ[y][w][f'{k}|{p}']['curve'][g][i] for g in OQ[y][w][f'{k}|{p}']['curve']) if b else OQ[y][w][f'{k}|{p}']['curve']['prior|1.0'][i] for i in range(len(CV))]
av=lambda w,k,p,b: np.mean([cur(y,w,k,p,b) for y in HO],0)
pan=lambda p: line([(100*c,100*v) for c,v in zip(CV,av('tract','ratio',p,False))],B2,'*')+line([(100*c,100*v) for c,v in zip(CV,av('tract','noratio',p,True))],'black!55','o',',densely dashed')+line([(100*c,100*v) for c,v in zip(CV,av('tract+lender','ratio',p,False))],B1,'square*')+line([(100*c,100*v) for c,v in zip(CV,av('tract+lender','noratio',p,True))],B1,'square',',densely dashed')
fig('FPREC',two('ymin=40,ymax=101,xmin=0,xmax=93,xlabel={Trials in which a record is named (\\%)}',("title={(a) Absent with probability 0.10},ylabel={Records named correctly (\\%)},legend style={at={(1.12,-0.32)},anchor=north,legend columns=2}",pan(.1)+'\\legend{{Tract, ratio},{Tract, no ratio (best $q$)},{Tract and lender, ratio},{Tract and lender, no ratio (best $q$)}}\n'),("title={(b) Absent with probability 0.25}",pan(.25))),'Precision and coverage when the loan may be missing from the file. The adversary names a record only if its confidence passes a threshold, which moves along each line. The attacker without the ratio is given, at every point, the choice of $q$ that suits it best among fifteen. FHLBank loans, mean of the holdout years.','fig:precision')
for w,u in (('tract','T'),('tract+lender','L')):
    for p,t in ((.1,'1'),(.25,'2')):
        for c in (.2,.5): i=CV.index(c); a=[cur(y,w,'ratio',p,False)[i] for y in HO]; b=[cur(y,w,'noratio',p,True)[i] for y in HO]; n=f'Q{u}{t}{int(100*c)}'; rg(n+'R',a); rg(n+'N',b); K[n+'WIN']=str(sum(x>y for x,y in zip(a,b)))
h27=[all(cur(y,'tract','ratio',p,False)[CV.index(c)]>cur(y,'tract','noratio',p,True)[CV.index(c)] for p in (.1,.25) for c in (.1,.2,.5)) for y in HO]
# ---- the repair on all loans
RL=(('now','same','Today'),('three fields','same','Ratio, points, origination charge'),('four fields','same','+ lender credits'),('five fields','same','+ total loan costs'),('five fields','relearned','The same, habits relearned')); GN=('total','neither','points','credits','both'); rows=[]
ga=lambda y,c,nm,w,s,g,k='ge90': RA[y][c][nm][w][s][g][k]
for nm,w,l in RL:
    cell=[]
    for c in (P,F):
        for g in GN: v=[ga(y,c,nm,w,'all',g) for y in YS]; cell.append(pc(np.mean(v),0 if nm=='now' else 1)+(f' ({pc(max(v),0 if nm=="now" else 1)})' if g=='total' else ''))
    if nm=='five fields' and w=='same': l='\\textbf{'+l+'}'
    rows.append(l+' & '+' & '.join(cell)+' \\\\')
table('TALL','The repair tested on all loans, by the fees that they carry.','tab:repair','@{}lcccccccccc@{}',r'& \multicolumn{5}{c}{Purchases} & \multicolumn{5}{c}{Refinances} \\'+'\n'+r'\cmidrule(lr){2-6}\cmidrule(l){7-11}'+'\n'+r'Fields coarsened & All & None & Points & Credits & Both & All & None & Points & Credits & Both \\',rows,"Per cent of loans known with at least 90\\% certainty to an attacker who combines bins, ratio, points, origination charge, lender credits, and total loan costs, and has the fee schedules of an earlier year. Averages over eight years, highest single year in parentheses. ``None'': neither points nor credits. The ratio is rounded up to a whole per cent, each charge to \\$100. In the last row the habits are learned again from the repaired file.",size='\\scriptsize',sep='2.6pt')
f5=[ga(y,c,'five fields',w,'all','total') for y in YS for c in (P,F) for w in ('same','relearned')]; g5=[ga(y,c,'five fields',w,'all',g) for y in YS for c in (P,F) for w in ('same','relearned') for g in GN]; K['R5MAX']=pc(max(f5)); K['R5GMAX']=pc(max(g5)); K['R5F']=pc(max(ga(y,c,'five fields',w,'fhlb','total') for y in YS for c in (P,F) for w in ('same','relearned')))
for c,t in C2: rg('RN'+t,(ga(y,c,'now','same','all','total') for y in YS)); rg('R3C'+t,(ga(y,c,'three fields','same','all','credits') for y in YS)); rg('R3F'+t,(ga(y,c,'three fields','same','fhlb','credits') for y in YS)); K['R5B'+t]=pc(np.mean([ga(y,c,'five fields','same','fhlb','total','exact') for y in YS]),0); K['RNB'+t]=pc(np.mean([ga(y,c,'now','same','fhlb','total','exact') for y in YS]),0)
rg('R3A',(ga(y,c,'three fields','same','all','total') for y in YS for c in (P,F))); rg('R3CA',(ga(y,c,'three fields','same','all','credits') for y in YS for c in (P,F))); rl=[ga(y,c,'five fields','relearned','all','total')-ga(y,c,'five fields','same','all','total') for y in HO for c in (P,F)]; print('relearning adds at most',max(rl)); K['RLMAX']=pc(max(max(rl),0),1)
for c,q in C2: rg('H5N'+q,(ga(y,c,'now','same','all','total','ge50') for y in YS)); rg('H5F'+q,(ga(y,c,'five fields',w,'all','total','ge50') for y in YS for w in ('same','relearned')))
RR=('now','three fields','four fields','five fields'); gl=(('neither','No points, no credits','black!55','o'),('points','Points','riskblue','*'),('credits','Lender credits','riskred','square*'),('both','Both','black','triangle*'))
rp=lambda c: ''.join(line([(i,100*np.mean([ga(y,c,nm,'same','all',g) for y in YS])) for i,nm in enumerate(RR)],col,mk) for g,_,col,mk in gl)
fig('FREP',two('ymin=0,ymax=65,xmin=-0.2,xmax=3.2,xtick={0,...,3},xticklabels={{Today},{Three\\\\fields},{Four\\\\fields},{Five\\\\fields}},xticklabel style={align=center,font=\\scriptsize}',("title={(a) Purchases},ylabel={Loans known (\\%)},legend style={at={(1.12,-0.32)},anchor=north,legend columns=4}",rp(P)+'\\legend{'+','.join('{'+l+'}' for _,l,_,_ in gl)+'}\n'),("title={(b) Refinances}",rp(F))),'Each repair closes the door for one group of loans. Loans known with 90\\% certainty, by the charges that they carry, for the rules of Table~\\ref{tab:repair}. Averages over eight years.','fig:defence')
# ---- adaptive: sister file and trained model
EY=[y for y in YS if 'ent_'+P in AD[y]]; en=lambda w,k='ge90': [AD[y]['ent_'+c][w][k] for y in EY for c in (P,F)]; rg('ENA',en('alone'),1); rg('ENE',en('enterprise')); rg('ENP',en('enterprise','payers90')); K['ENAM']=pc(max(en('alone')),1)
bo=lambda s,k: [AD[y]['boost_'+c][s][k] for y in YS for c in (P,F)]; K['BOX']=pc(max(bo('cert','ge90')+bo('fhlb','ge90')),1); K['BOM']=pc(np.mean(bo('cert','ge90')+bo('fhlb','ge90')),1); K['BOE']=pc(np.mean(bo('fhlb','exact')),0); n9=sum(bo('cert','n90')+bo('fhlb','n90')); K['BOA']=pc(sum((a or 0)*n for s in ('cert','fhlb') for a,n in zip(bo(s,'acc90'),bo(s,'n90')) if a is not None)/sum(n for s in ('cert','fhlb') for a,n in zip(bo(s,'acc90'),bo(s,'n90')) if a is not None),0)
# ---- supervised rival on the present file
su=lambda s,k,c,ys=HO: [SU[y][c][s][k] for y in ys]
for c,t in C2:
    K['SVSB'+t]=pc(np.mean(su('fhlb_boost','ge90',c)),0); K['SVSO'+t]=pc(np.mean(su('fhlb_ours','ge90',c)),0)
    for s,u in (('boost','B'),('ours','O'),('fhlb_boost','BX'),('fhlb_ours','OX')): K['SV'+u+t]=pc(np.mean(su(s,'exact',c)),0)
pw=lambda ss,ys=HO: sum((SU[y][c][s]['acc90'] or 0)*SU[y][c][s]['ge90'] for y in ys for c in (P,F) for s in ss if SU[y][c][s]['acc90'])/sum(SU[y][c][s]['ge90'] for y in ys for c in (P,F) for s in ss if SU[y][c][s]['acc90']); K['SVPB'],K['SVPO']=pc(pw(['fhlb_boost']),0),pc(pw(['fhlb_ours']),0); K['SVCB'],K['SVCO']=pc(pw(['boost']),0),pc(pw(['ours']),0)
okb=lambda y: all(SU[y][c]['boost']['exact']<=SU[y][c]['ours']['exact']+.02 and (SU[y][c]['boost']['acc90'] is None or SU[y][c]['boost']['acc90']<SU[y][c]['ours']['acc90']) for c in (P,F))
# ---- support of the headline figure
w_=[SP[y]['fhlb_w'] for y in YS]; rg('WR',(q['raw'] for q in w_),1); rg('WW',(q['weighted'] for q in w_),1); K['WWCI']=pc(min(q['ci'][0] for q in w_),1); c_=[SP[y]['cert_w'] for y in YS]; rg('CWR',(q['raw'] for q in c_),1); rg('CWW',(q['weighted'] for q in c_),1); K['CWCI']=pc(min(q['ci'][0] for q in c_),1); K['WST']=pc(np.mean([q['stated'] for q in w_]),1)
ds=(('amount','Loan amount, median (\\$ thousand)',1e-3,0),('value','Home value, median (\\$ thousand)',1e-3,0),('at80','Ratio of exactly 80\\% (\\%)',100,0),('dec3','Three decimals (\\%)',100,0),('purchase','Purchases (\\%)',100,0),('points','Points paid (\\%)',100,0),('credits','Lender credits (\\%)',100,0),('income','Income, median (\\$ thousand)',1,0),('lenders','Lenders per year',1,0))
rows=[f"{l} & {np.mean([SP[y]['fhlb'][k]*z for y in YS]):,.{d}f} & {np.mean([SP[y]['all'][k]*z for y in YS]):,.{d}f} \\\\" for k,l,z,d in ds]
table('A_TSUP','FHLBank loans compared with all conventional loans.','tab:support','@{}lcc@{}',r'& FHLBank loans & All loans \\',rows,'Means over the eight years of the yearly medians, shares, and counts.')
# ---- usefulness
nm_={'Black':'Black borrowers','Hispanic':'Hispanic borrowers','Asian':'Asian borrowers'}; rows=[]; shift=[]
for k,l in (('rate_gap','Interest rate, basis points'),('rate_gap_points','Interest rate given points and credits, basis points'),('points_gap','Points less credits, basis points of the loan'),('denial_gap','Denial, percentage points')):
    rows.append(f"\\emph{{{l}}} & & & & \\\\")
    for i,n in enumerate(US[2023][k]['names']):
        o=[US[y][k]['original']['b'][i] for y in YS]; r=[US[y][k]['repaired']['b'][i] for y in YS]; se=[US[y][k]['original']['se'][i] for y in YS]; z=[US[y][k]['shift_se'][i] for y in YS]; shift+=z; rows.append(f"\\quad {nm_.get(n,n.replace('%',chr(92)+'%').capitalize())} & {np.mean(o):.2f} & {np.mean(r):.2f} & {np.mean(se):.2f} & {max(z):.3f} \\\\".replace(' -',' $-$'))
for y in YS: shift+=US[y]['rate_gap_linear']['shift_se']+US[y]['cost_gap']['shift_se']
K['USH']=f"{np.ceil(100*max(shift))/100:.2f}"; assert all(US[y]['bunching']['original']==US[y]['bunching']['repaired'] for y in YS); K['USN']=f"{sum(US[y]['rate_gap']['n'] for y in YS)/1e6:.1f}"
table('TUSE','Published kinds of analysis on the present and on the repaired file.','tab:useful','@{}lcccc@{}',r'Gap relative to other borrowers, or slope & Present & Repaired & Std.\ error & Largest shift \\',rows,'Estimates averaged over the eight years. 30-year loans to owner-occupiers, up to one million per year. Controls: ratio in the steps used for pricing, debt-to-income ratio, age, income, amount, lender, and county. Standard errors are clustered by lender. ``Largest shift\'\' is the largest change in any year in units of the standard error.',size='\\scriptsize',sep='5pt')
# ---- second publisher
rows=[]
for b in ('25-50','55-100','105-250','255-500','505-1000','over 1000'):
    q=UK['bands'][b]; rows.append(f"{b.replace('-','--')} & {q['tables']:,} & {pc(q['unique']/q['tables'],0)} & {pc(q['agree']/q['pairs'],0)} & {pc(q['zero_pos']/q['zero'],0)} \\\\".replace(',','{,}'))
table('TUK','The same leak in official counts of learners in England.','tab:uk','@{}lcccc@{}',r'Published & & Exact total & Breakdowns & Zero counts beside \\'+'\n'+r'total & Tables & fixed (\%) & agree (\%) & a positive share (\%) \\',rows,'Each table is one breakdown, such as age or sex, of one cell of the release for 2024/25. ``Exact total fixed\'\': exactly one of the five possible totals fits all published shares. ``Breakdowns agree\'\': two breakdowns of the same cell, solved separately, give the same total; guesses would agree in 20\\% of pairs.',size='\\footnotesize')
b=UK['bands']; sm=[b[k] for k in ('25-50','55-100','105-250')]; K['UKT']=f"{UK['total']['tables']:,}".replace(',','{,}'); K['UKS']=pc(sum(q['unique'] for q in sm)/sum(q['tables'] for q in sm),0); K['UKG']=pc(sum(q['agree'] for q in sm)/sum(q['pairs'] for q in sm),0); K['UKZ']=f"{UK['total']['zero_pos']:,}".replace(',','{,}'); K['UKZA']=f"{UK['total']['zero']:,}".replace(',','{,}'); K['UKSN']=f"{sum(q['tables'] for q in sm):,}".replace(',','{,}')
# ---- second loans
fl=[SL[y][P]['cert_flag'] for y in YS]; rg('SLF',(SL[y][P]['flag_share'] for y in YS),1); nf=sum(q['n90'] for q in fl); K['SLN']=str(nf); K['SLA']=pc(sum((q['acc90'] or 0)*q['n90'] for q in fl)/nf,0); rg('SLS',(q['ge90'] for q in fl if q['n']>=50)); rg('SLC',(SL[y]['fhlb']['close']['acc90'] for y in YS)); K['SLG']=pc(max(1-SL[y]['fhlb']['close']['n']/SL[y]['fhlb_n'] for y in YS),1)
# ---- predictions, new rows
hit={24:sum(max(ga(y,c,'five fields','relearned','all','total') for c in (P,F))<=.02 and max(ga(y,c,'five fields','relearned','all',g) for c in (P,F) for g in GN)<=.03 for y in HO),25:sum(min(ga(y,c,'three fields','same','all','credits') for c in (P,F))>=.05 for y in HO),26:sum(max(ga(y,c,'five fields','relearned','all','total')-ga(y,c,'five fields','same','all','total') for c in (P,F))<=.005 for y in HO),27:sum(h27),28:sum(SP[y]['fhlb_w']['weighted']>=.95 for y in HO),29:sum(okb(y) for y in HO),30:sum(max(max(US[y][k]['shift_se']) for k in ('rate_gap','rate_gap_points','denial_gap','points_gap'))<1 for y in HO)}
# ---- prediction tables: full one for the appendix, main one for the paper
import re
new=[r'\midrule']+[f"H{n} & {a} & {b_} & {hit[n]} of 7 \\\\" for n,a,b_ in (
 (24,'Five fields coarse, attacker relearns: $\\leq$2\\% of all loans exposed, $\\leq$3\\% in every group',f"$\\leq${K['R5MAX']}\\%; $\\leq${K['R5GMAX']}\\%"),
 (25,'Three fields coarse: $\\geq$5\\% of loans with credits still exposed',f"{K['R3CA_LO']}--{K['R3CA_HI']}\\%"),
 (26,'Relearning adds at most 0.5 points',f"at most {K['RLMAX']}"),
 (27,'Loan may be missing: ratio attacker more precise at coverage 10, 20, and 50\\%, rival with best $q$',f"{K['QT150R_LO']}--{K['QT150R_HI']}\\% v.\\ {K['QT150N_LO']}--{K['QT150N_HI']}\\% (at 50\\%, absent 0.10)"),
 (28,'Confident answers $\\geq$95\\% right when weighted to all loans',f"{K['WW_LO']}--{K['WW_HI']}\\%"),
 (29,'Boosted trees with labels and pairs: exact recovery not above ours by more than 2 points, less often right when sure',f"certified loans: {K['SVCB']} v.\\ {K['SVCO']}\\% right when sure"),
 (30,'Repaired file: estimates move by less than one standard error',f"at most {K['USH']}"))]
v=K['THYP']; i=v.index('\\midrule')+9; j=v.index('\\bottomrule'); body=[l for l in v[i:j].strip().split('\n') if l.strip()]
o7=[l for l in body if l.startswith('H7 ')]; assert len(o7)==1; body[body.index(o7[0])]=f"H7 & Recovery falls with fewer decimals, all loans & holds for refinances in 7, for purchases in {K['H7P']} & {K['H7P']} of 7 \\\\"
o17=[l for l in body if l.startswith('H17 ')]; assert len(o17)==1; body[body.index(o17[0])]=o17[0].replace('0.0\\%','0.0\\% by construction')
cap='Ranges are over the holdout years; P denotes purchases and R refinances. H1--H7 were fixed before any of these files was analysed, H8--H14, H15--H23, and H24--H30 after the earlier tests and before their own. H7 counts a year for purchases if three decimals add at least two points to two decimals. H14 was run for 2019, 2021, 2024 and 2025, H22 for 2018, 2020, 2022 and 2024.'
table('THYP','Predictions with thresholds, and their outcomes.','tab:hypall','@{}lp{6.0cm}p{4.0cm}l@{}',r'& Prediction & Outcome & Holds in \\',body+new,cap,size='\\scriptsize')
main=[l for l in body if l.split(' ')[0] in ('H1','H2','H8','H11','H16','H20') and 'all bins' not in l]
table('THYPM','The predictions behind the main claims, and their outcomes.','tab:hyp','@{}lp{6.0cm}p{4.0cm}l@{}',r'& Prediction & Outcome & Holds in \\',main+[l for l in new if not l.startswith('H29 ')],'Ranges are over the holdout years; P denotes purchases and R refinances. H1--H7 were fixed before any of these files was analysed, the later groups after the earlier tests and before their own. All 30 predictions are in the replication package, and Section~\\ref{sec:discussion} names the seven that missed a threshold.',size='\\scriptsize')
MISS7={k:v_ for k,v_ in hit.items() if v_<7}; print('H24-H30',hit,'missed',MISS7) if __name__=='__main__' else None
assert set(MISS7)<={29}; K['MISS7']='' if not MISS7 else f"H29 failed in {['no','one','two','three'][7-MISS7[29]]} years, when the few confident answers of the trees on certified purchases were right slightly more often than ours. "
if __name__=='__main__':
    print('H24-H30',hit); print(' | '.join(f'{k}={v}' for k,v in K.items() if len(v)<40 and k not in x3.K0))  if hasattr(x3,'K0') else None
    new=['XNH','H7P','SRA_LO','SRA_HI','SNA_LO','SNA_HI','SRL_LO','SRL_HI','SNL_LO','SNL_HI','SGL_LO','SGL_HI','SAL_LO','SAL_HI','SGCL_LO','SGCL_HI','R5MAX','R5GMAX','R5F','R5BP','R5BR','RNBP','RNBR','RLMAX','R3A_LO','R3A_HI','R3CA_LO','R3CA_HI','RNP_LO','RNP_HI','RNR_LO','RNR_HI','ENAM','ENE_LO','ENE_HI','ENP_LO','ENP_HI','BOX','BOE','BOA','SVBP','SVOP','SVBR','SVOR','SVBXP','SVOXP','SVBXR','SVOXR','SVPB','SVPO','SVCB','SVCO','SVSBP','SVSOP','SVSBR','SVSOR','BOM','WR_LO','WR_HI','WW_LO','WW_HI','WWCI','WST','CWR_LO','CWR_HI','CWW_LO','CWW_HI','CWCI','USH','USN','UKT','UKS','UKG','UKZ','UKZA','UKSN','SLF_LO','SLF_HI','SLN','SLA','SLS_LO','SLS_HI','SLC_LO','SLC_HI','SLG']+[k for k in K if k[:2] in ('QT','QL')]
    for a in range(0,len(new),8): print(' | '.join(f'{k}={K[k]}' for k in new[a:a+8]))
    for t in ('TSTEP','TALL','TUSE','TUK','A_TSUP'): print(K[t][K[t].index('\\midrule'):K[t].index('\\bottomrule')])
