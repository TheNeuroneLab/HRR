"""Stage-4 numbers, tables and figures. Extends 22_exhibits2.py."""
import importlib.util,os,numpy as np
R=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sp=importlib.util.spec_from_file_location('ex2',R+'/code/22_exhibits2.py'); e=importlib.util.module_from_spec(sp); sp.loader.exec_module(e); K=e.K
J,pc,table,fig,co,YS,HO,P,F,rg,dec=[getattr(e,k) for k in 'J pc table fig co YS HO P F rg dec'.split()]; star=e.star; mean=lambda f,ys=HO: float(np.mean([f(y) for y in ys]))
RT,OP,BN,GR,ML,RP={},{},{},{},{},{}
for d,n in ((RT,'routes'),(OP,'open'),(BN,'bins'),(GR,'groups'),(ML,'ml'),(RP,'rrep')): d.update({y:J(f'{n}_{y}') for y in YS})
SY={(y,c):J(f'syn_{y}_{c}') for y in (2018,2020,2022,2024) for c in (0,1)}; C2=((P,'P'),(F,'R')); B1,B2='riskblue','riskred'
line=lambda pts,c,mk,sty='': f"\\addplot[{c},mark={mk},mark size=1.7pt{sty}] coordinates {{{co(pts)}}};\n"
barp=lambda v,c: f"\\addplot[draw=none,fill={c}] coordinates {{{co([(i,round(x,3)) for i,x in enumerate(v) if x==x])}}};\n"
def two(opts,p1,p2,h='5.2cm',sep='1.5cm'): return f"\\begin{{tikzpicture}}\n\\begin{{groupplot}}[group style={{group size=2 by 1,horizontal sep={sep}}},researchaxis,width=0.49\\linewidth,height={h},{opts}]\n\\nextgroupplot[{p1[0]}]\n{p1[1]}\\nextgroupplot[{p2[0]}]\n{p2[1]}\\end{{groupplot}}\n\\end{{tikzpicture}}"
# ---- H15, H16 fee fields
k15='up1|hundred|cents'; k15b='up1|hundred|hundred'; pay=lambda c,k,ys=HO: [RT[y][c]['payers'][k]['ge90'] for y in ys]
for c,t in C2:
    rg('O'+t,pay(c,k15)); rg('OB'+t,pay(c,k15b),1); rg('OA'+t,(RT[y][c]['cert'][k15]['acc90'] for y in HO)); rg('OL'+t,(RT[y][c]['listed'] for y in HO)); rg('CB'+t,(RT[y][c]['fhlb_credits']['ratio']['ge90'] for y in HO)); rg('CA'+t,(RT[y][c]['fhlb_credits']['ratio+credits']['ge90'] for y in HO)); rg('CX'+t,(RT[y][c]['fhlb_credits']['ratio+credits']['acc90'] or np.nan for y in HO))
    for nm,k in (('NOW','dec3|cents|none'),('RAT','up1|cents|none'),('PTS','dec3|hundred|cents'),('TWO',k15),('ALL',k15b)): K['X'+nm+t]=pc(np.mean(pay(c,k,YS)),0)
K['XALLMAX']=pc(max(v for c,_ in C2 for v in pay(c,k15b,YS))); K['CRSH_LO'],K['CRSH_HI']=pc(min(RT[y][c]['credits']['share'] for y in HO for c,_ in C2),0),pc(max(RT[y][c]['credits']['share'] for y in HO for c,_ in C2),0)
# ---- H17, H18 open world
o=lambda s,er,k,f: [OP[y][s][str(er)][k][f] for y in HO]
for s,t in (('fhlb','X'),('cert','C')):
    for pi,u in ((0,'0'),(.1,'1'),(.25,'2'),(.5,'5')):
        rg(f'W{t}{u}',o(s,0,f'ratio|{pi}','sure')); rg(f'WP{t}{u}',o(s,0,f'ratio|{pi}','precision')); rg(f'WN{t}{u}',o(s,0,f'noratio|{pi}','sure')); rg(f'WF{t}{u}',o(s,0,f'ratio|{pi}','false_alarm'))
    for er,u in ((50,'a'),(500,'b'),(1000,'c')): rg(f'E{t}{u}',o(s,er,'ratio|0','right')); rg(f'EN{t}{u}',o(s,er,'noratio|0','right')); rg(f'ES{t}{u}',o(s,er,'ratio|0.1','sure')); rg(f'EP{t}{u}',o(s,er,'ratio|0.1','precision'))
PI=(0,.1,.25,.5); ER=(0,50,500,1000); m=lambda s,er,k,f: 100*np.mean(o(s,er,k,f))
fig('FOPEN',two('ymin=0',("title={(a) Is the loan in the file?},ymax=80,xtick={0,1,2,3},xticklabels={0,10,25,50},xlabel={Prior chance that it is absent (\\%)},ylabel={Record named, 90\\% sure (\\%)},legend pos=north east",line([(i,m('fhlb',0,f'ratio|{p}','sure')) for i,p in enumerate(PI)],B1,'*')+line([(i,m('cert',0,f'ratio|{p}','sure')) for i,p in enumerate(PI)],B2,'square*')+line([(i,m('fhlb',0,f'noratio|{p}','sure')) for i,p in enumerate(PI)],'black!55','o',',densely dashed')+'\\legend{{Ratio, FHLBank},{Ratio, certified},{No ratio, FHLBank}}\n'),
 ("title={(b) Amount known roughly},ymax=100,xtick={0,1,2,3},xticklabels={0,50,500,1000},xlabel={Error of the known amount (\\$, up to)},ylabel={Right record (\\%)},legend pos=south west",''.join(line([(i,m(s,er,f'{k}|0','right')) for i,er in enumerate(ER)],c,mk,st) for s,k,c,mk,st in (('fhlb','ratio',B1,'*',''),('cert','ratio',B2,'square*',''),('fhlb','noratio',B1,'o',',densely dashed'),('cert','noratio',B2,'square',',densely dashed'))))),
 'Re-identification when less is known, averages over the holdout years. Panel (a) varies the prior probability $\\pi_0$ that the loan is absent, panel (b) the precision of the known amount. Dashed lines show the no-ratio attacker.','fig:open')
# ---- H19 wide bins
gd=lambda c,W,d,f: mean(lambda y: [g for g in BN[y][c]['grid'] if g['W']==W and g['d']==d][0][f])
for c,t in C2:
    K['BW'+t]=pc(gd(c,100000,3,'exact'),0); K['BD'+t]=pc(gd(c,10000,1,'exact'),0); K['BB'+t]=pc(gd(c,10000,3,'exact'),0); K['BD2'+t]=pc(gd(c,10000,2,'exact'),0); K['B0'+t]=pc(gd(c,10000,0,'exact'),0)
def bp(c,f): return ''.join(line([(round(gd(c,W,d,'N'),2),100*gd(c,W,d,f)) for d in (3,2,1,0)],cl,mk) for W,cl,mk in ((10000,B1,'*'),(20000,B2,'square*'),(50000,'black!75','triangle*'),(100000,'black!45','diamond*')))
for c,t in C2: K['BSW'+t]=pc(gd(c,100000,3,'ge90'),0); K['BSB'+t]=pc(gd(c,10000,3,'ge90'),0); K['BS2'+t]=pc(gd(c,10000,2,'ge90'),0)
XN_='xlabel={Pairs left by the counting law, $N$}'
fig('FBINS',"\\begin{tikzpicture}\n\\begin{groupplot}[group style={group size=2 by 2,horizontal sep=1.5cm,vertical sep=1.3cm},researchaxis,width=0.49\\linewidth,height=4.9cm,xmode=log,ymin=0]\n\\nextgroupplot[title={(a) Refinances},ylabel={$\\geq$90\\% sure (\\%)},ymax=62,legend pos=north east]\n"+bp(F,'ge90')+"\\legend{\\$10{,}000 bins,\\$20{,}000,\\$50{,}000,\\$100{,}000}\n\\nextgroupplot[title={(b) Purchases},ymax=20]\n"+bp(P,'ge90')+"\\nextgroupplot[ylabel={Exact recovery (\\%)},ymax=85,"+XN_+"]\n"+bp(F,'exact')+"\\nextgroupplot[ymax=85,"+XN_+"]\n"+bp(P,'exact')+"\\end{groupplot}\n\\end{tikzpicture}",
 'Wider bins against fewer decimals, certified loans, averages over the holdout years. The upper panels show amounts known with at least 90\\% certainty, the lower panels all exact recoveries. Along each line the ratio has three, two, one, and no decimals, from left to right.','fig:bins')
rb=lambda k,f: [BN[y]['reid'][k][f] for y in HO]; K['BRN'],K['BRW']=pc(np.mean(rb('10000|ratio','right')),0),pc(np.mean(rb('100000|ratio','right')),0); K['BSN'],K['BSW']=pc(np.mean(rb('10000|ratio','sure')),0),pc(np.mean(rb('100000|ratio','sure')),0); K['BCW']=pc(np.mean(rb('100000|ratio','chance')),0)
# ---- H20 home value
for c,t in C2:
    rg('V'+t,(BN[y][c]['value_fhlb']['exact'] for y in HO)); rg('VS'+t,(BN[y][c]['value_fhlb']['ge90'] for y in HO))
rg('VA',(BN[y][c]['value_fhlb']['acc90'] for y in HO for c,_ in C2)); K['VTOL']=dec(max(BN[y][c]['value_fhlb']['tol'] for y in HO for c,_ in C2),0)
# ---- H21 groups, bits
LT=['5-50','50-60','60-70','70-75','75-79.9995','79.9995-80.0005','80.0005-90','90-95','95-110']; lt=lambda c,k: [100*mean(lambda y: GR[y][c]['groups']['ltv'].get(q,{}).get(k,np.nan)) for q in LT]
for c,t in C2:
    rg('T80'+t,(GR[y][c]['groups']['ltv'][LT[5]]['ratio'] for y in HO),1); rg('T80F'+t,(GR[y][c]['groups']['ltv'][LT[5]]['fee'] for y in HO)); K['T50'+t]=pc(lt(c,'ratio')[0]/100,0); K['T79'+t]=pc(lt(c,'ratio')[4]/100,0)
    for k,u in (('none','N'),('ratio','R'),('fee','F')): K[f'BI{u}{t}']=dec(mean(lambda y: GR[y][c]['bits'][k]),1)
    st=[v['fee'] for y in HO for v in GR[y][c]['groups']['state'].values()]; iq=[GR[y][c]['groups']['income'][a]['fee'] for y in HO for a in ('low','middle','high')]; rg('IQ'+t,iq)
    sa={u:np.mean([GR[y][c]['groups']['state'][u]['fee'] for y in HO if u in GR[y][c]['groups']['state']]) for u in GR[2021][c]['groups']['state']}; rg('ST'+t,sa.values())
    K['DG'+t]=str(max(round(100*(max(v)-min(v))) for v in [[GR[y][c]['groups']['income'][a]['fee'] for a in ('low','middle','high')] for y in HO]))
XL='xtick={0,...,8},xticklabels={$\\leq$50,--60,--70,--75,--80,\\textbf{80},--90,--95,$>$95},xticklabel style={rotate=60,anchor=east,font=\\scriptsize}'
fig('FLTV',two('ybar,bar width=4pt,ymin=0,ymax=68,enlarge x limits=0.07,xlabel={Loan-to-value ratio (\\%)},'+XL,("title={(a) Purchases},ylabel={Known, 90\\% sure (\\%)},legend pos=north east",barp(lt(P,'ratio'),B1)+barp(lt(P,'fee'),'black!35')+'\\legend{Ratio,Ratio and points}\n'),("title={(b) Refinances}",barp(lt(F,'ratio'),B2)+barp(lt(F,'fee'),'black!35'))),
 'Who stays hidden. Share of all loans whose exact amount is known with at least 90\\% certainty, by published ratio. The class ``80\'\' holds loans at exactly 80\\%, and its neighbours exclude them. Averages over the holdout years. Refinances above 95\\% are too few to show.','fig:ltv')
X_=np.arange(.5,14.01,.5); cum=lambda c,k: [(float(x),round(100*float(v),2)) for x,v in zip(X_,np.cumsum(np.mean([GR[y][c]['hist'][k] for y in HO],0)))]
bt=lambda c: line([(0,0)]+cum(c,'none'),'black!55','none')+line([(0,0)]+cum(c,'ratio'),B1,'none')+line([(0,0)]+cum(c,'fee'),B2,'none',',densely dashed')
fig('FBITS',two('xmin=0,xmax=12,ymin=0,ymax=103,xlabel={Bits still unknown about the amount}',("title={(a) Purchases},ylabel={Share of loans (\\%)},legend pos=south east",bt(P)+'\\legend{Both bins,Plus ratio,Plus points}\n'),("title={(b) Refinances}",bt(F))),
 'What each field takes away. Cumulative distribution of the posterior entropy of the hidden amount, for all loans, averaged over the holdout years.','fig:bits')
# ---- population by year and by amount
PO=e.PO; mln=lambda k: [sum(PO[y][c][k] for c,_ in C2)/1e6 for y in YS]; a_,b_=mln('ge90_ratio'),mln('ge90_fee'); AM=['25-100','100-200','200-300','300-400','400-600','600-1000','1000-10000']; am=lambda c: [100*mean(lambda y: GR[y][c]['groups']['amount'][q]['fee']) for q in AM]
K['PSH']=pc(sum(b_)/(sum(PO[y][c]['n'] for y in YS for c,_ in C2)/1e6),0); rg('AMP',[v/100 for v in am(P)]); rg('AMR',[v/100 for v in am(F)])
fig('FYEAR',two('',("title={(a) Loans known per year},ybar stacked,bar width=9pt,ymin=0,ymax=5,xtick={0,...,7},xticklabels={18,19,20,21,22,23,24,25},enlarge x limits=0.09,xlabel={Year (20--)},ylabel={Million loans},legend pos=north east",barp(a_,B1)+barp([q-p for p,q in zip(a_,b_)],'black!35')+'\\legend{Ratio,Added by points}\n'),("title={(b) By size of the loan},ymin=0,ymax=70,xtick={0,...,6},xticklabels={--100,--200,--300,--400,--600,--1000,$>$1000},xticklabel style={rotate=45,anchor=east,font=\\scriptsize},xlabel={Loan amount (\\$ thousand)},ylabel={Known, 90\\% sure (\\%)},legend pos=north east",line(list(enumerate(am(P))),B1,'*')+line(list(enumerate(am(F))),B2,'square*')+'\\legend{Purchases,Refinances}\n')),
 'The scale of the leak. Panel (a) counts all loans of the sample whose exact amount the attack names with at least 90\\% certainty. Panel (b) gives the share by loan size, from ratio and points, averaged over the holdout years.','fig:year')
# ---- H22 synthetic
NS=('300','1000','3000','10000','30000','100000'); sy=lambda c,f: [(int(n),float(np.mean([SY[y,c]['learn'][n][f] for y in (2018,2020,2022,2024)]))) for n in NS]; orc=lambda c: 100*np.mean([SY[y,c]['oracle']['exact'] for y in (2018,2020,2022,2024)]); gap=[SY[k]['oracle']['exact']-SY[k]['learn']['30000']['exact'] for k in SY]; K['SGAP']=pc(max(gap),1); rg('SACC',(SY[k]['learn']['30000']['acc90'] for k in SY)); rg('SO',(SY[k]['oracle']['exact'] for k in SY)); rg('SVAL',(SY[k]['learn']['30000']['value'] for k in SY))
fig('FSYN',two('xmode=log,xlabel={Records used for learning}',("title={(a) Distance from the true habits},ylabel={Total variation distance},ymin=0,ymax=0.6,legend pos=south west",''.join(line(sy(c,f),cl,mk,st) for c,f,cl,mk,st in ((0,'tvL',B1,'*',''),(0,'tvV',B1,'o',',densely dashed'),(1,'tvL',B2,'square*',''),(1,'tvV',B2,'square',',densely dashed')))+'\\legend{{Loan, purchases},{Value, purchases},{Loan, refinances},{Value, refinances}}\n'),
 ("title={(b) Exact recovery},ylabel={Loans (\\%)},ymin=30,ymax=80,legend pos=south east",''.join(line([(n,100*v) for n,v in sy(c,'exact')],cl,mk)+f"\\addplot[{cl},densely dotted,forget plot] coordinates {{(300,{orc(c):.4g}) (100000,{orc(c):.4g})}};\n" for c,cl,mk in ((0,B1,'*'),(1,B2,'square*')))+'\\legend{Purchases,Refinances}\n')),
 'Learning without labels on synthetic files with known truth, drawn from the models of four years. Dotted lines show an attacker who is told the true habits.','fig:synthetic')
it=[SY[k]['iter'] for k in SY]; K['ITG']=pc(max(abs(i_['10']['exact']-i_['20']['exact']) for i_ in it),1)
# ---- H23 machine learning
ml=lambda c,n,f: [ML[y][c][n][f] for y in HO]
for c,t in C2:
    for n,u in (('forest','F'),('neighbours','K'),('ours','O')): K[f'ML{u}{t}']=pc(np.mean(ml(c,n,'exact')),0)
K['MLA_P']=pc(np.nanmean([v or np.nan for v in ml(P,'forest','acc90')]),0); K['MLAO_P']=pc(np.nanmean([v or np.nan for v in ml(P,'ours','acc90')]),0)
# ---- repair figure and table
rp=lambda k,f: 100*np.mean([RP[y][k][f] for y in YS]); PLm=[100*np.mean([e.PL[y]['bothbins'][k] for y in YS]) for k in ('right','conf90')]; RK=['dec3|cents|none','up1|hundred|cents','up1|hundred|hundred']
K.update({'RRN':f"{rp(RK[0],'right'):.0f}",'RRNS':f"{rp(RK[0],'conf90'):.0f}",'RR2':f"{rp(RK[1],'right'):.0f}",'RR2S':f"{rp(RK[1],'conf90'):.0f}",'RR3':f"{rp(RK[2],'right'):.0f}",'RR3S':f"{rp(RK[2],'conf90'):.0f}"})
CATS=['Now','Ratio','Points','Ratio,\\\\points','All\\\\three']; tk='xtick={0,...,4},xticklabels={'+','.join('{%s}'%c for c in CATS)+'},xticklabel style={align=center,font=\\scriptsize}'; k5=['dec3|cents|none','up1|cents|none','dec3|hundred|cents',k15,k15b]; C4=['Now','Ratio,\\\\points','All\\\\three','Mid-\\\\points']
fig('FDEF',two('ybar,ymin=0,bar width=7pt,legend style={at={(0.5,1.14)},anchor=south,legend columns=2},title style={yshift=-2pt}',("title={(a) Amount known},ymax=80,ylabel={Per cent of loans},enlarge x limits=0.14,"+tk,barp([100*np.mean(pay(P,k,YS)) for k in k5],B1)+barp([100*np.mean(pay(F,k,YS)) for k in k5],B2)+'\\legend{Purchases,Refinances}\n'),("title={(b) Record found},ymax=105,enlarge x limits=0.18,xtick={0,...,3},xticklabels={"+','.join('{%s}'%c for c in C4)+"},xticklabel style={align=center,font=\\scriptsize}",barp([rp(k,'right') for k in RK]+PLm[:1],B1)+barp([rp(k,'conf90') for k in RK]+PLm[1:],'black!35')+'\\legend{Right record,$\\geq$90\\% sure}\n'),h='5.6cm',sep='1.6cm'),
 'Fields repaired, from none to three: the ratio rounded up to a whole per cent, points and origination charges rounded to \\$100. Panel (a) shows borrowers with points, panel (b) certified loans that share their bin. ``Midpoints\'\' is the floor set by the bins. Averages over eight years.','fig:defence')
g,ut,lu,rr=e.g,e.ut,e.lu,e.rr; mx=lambda c,k: max(pay(c,k,YS))
def urow(u): return {'0':'0 & 0 & 0','lap':f"{lu(0,'mae'):.2f} & {lu(1,'mae'):.2f} & {pc(lu(0,'wrong80'))}"}.get(u) or f"{ut(0,u,'mae'):.2f} & {ut(1,u,'mae'):.2f} & "+(pc(ut(0,u,'wrong80')) if ut(0,u,'wrong80')>0 else '0')
new=lambda n,a,b,k,r,u: f"{n} & {a} & {b} & "+' & '.join(f"{pc(np.mean(pay(c,k,YS)))} ({pc(mx(c,k))})" for c in (P,F))+' & '+(f"{rp(r,'right'):.0f} & {rp(r,'conf90'):.0f}" if r else '-- & --')+f" & {urow(u)} \\\\"
old=lambda n,a,k,rn,src,u: f"{n} & {a} & none & "+' & '.join(f"{pc(g(c,k,'pay_ge90'))} ({pc(g(c,k,'pay_ge90',max))})" for c in (0,1))+' & '+(f"{pc(rr(rn,'attack',src),0)} & {pc(rr(rn,'conf90',src),0)}" if rn else '-- & --')+f" & {urow(u)} \\\\"
table('TDEF','Publication rules for the ratio, the points, and the origination charge.','tab:defence','@{}lllccccccc@{}',r'& & & \multicolumn{2}{c}{Amount known, $\geq$90\% sure} & \multicolumn{2}{c}{Record found} & \multicolumn{3}{c}{Cost to users} \\'+'\n'+r'\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(l){8-10}'+'\n'+r'& & Orig. & & & & $\geq$90\% & \multicolumn{2}{c}{Ratio error} & Wrong \\'+'\n'+r'\cmidrule(lr){8-9}'+'\n'+r'Ratio & Points & charge & Purchases & Refinances & Right & sure & Purch. & Refin. & side of 80 \\',
 [new('Three decimals','cents','cents',k5[0],RK[0],'0'),new('Per cent, up','cents','cents',k5[1],None,'up1'),new('Three decimals','\\$100','cents',k5[2],None,'0'),new('Per cent, up','\\$100','cents',k15,RK[1],'up1'),r'\textbf{Per cent, up} & \textbf{\$100} & \textbf{\$100} & '+new('','','',k15b,RK[2],'up1').split('&',3)[3].strip(),r'\midrule',old('Per cent, up','per cent','up1|pct','whole+pct',e.RB,'up1'),old('Laplace noise','per cent','laplace|pct',None,None,'lap'),old('Fives, up','per cent','five|pct','five',e.RB,'up5'),
  f"Of midpoints & per cent & none & 0 & 0 & {PLm[0]:.0f} & {PLm[1]:.0f} & {urow('mid')} \\\\"],
 "Averages over the eight years, highest single year in parentheses. ``Amount known'' refers to loans with points, a three-decimal ratio and at least \\$100{,}000, ``Record found'' to the test of Table~\\ref{tab:reid} on certified loans. ``Up'' rounds up to a whole per cent or a multiple of five. Points in per cent are multiples of 1/8. The noise has scale 0.25. ``Ratio error'' is the mean absolute change in points, and ``Wrong side of 80'' the per cent of purchases moved across 80\\%. Rows with -- were tested for amounts only.",size='\\scriptsize',sep='2.3pt')
for c,t in C2: K['BG'+t]=pc(np.mean([RT[y][c]['cert'][k15b]['exact'] for y in YS]),0)
K['T80MAX']=pc(max(GR[y][c]['groups']['ltv'][LT[5]]['ratio'] for y in YS for c,_ in C2),1)
# ---- shorter notes and captions (stage 5)
def reno(k,t):
    v=K[k]; i=v.index('\\tnote{'); K[k]=v[:i]+"\\tnote{"+t+"}\n\\end{table}"
DV=' $^*$Development year.'
reno('TSAMPLE',"Records count every application and purchased loan. First-lien conventional loans are originated, closed-end, forward, non-business loans on one to four units. ``Consistent with bins'': some pair of amounts in the two bins produces the ratio."+DV)
reno('TREC',"Per cent of all certified loans. ``Exact'' allows only for the rounding of the fee, at most \\$5 and mostly \\$1 or \\$2. Brackets give 95\\% intervals that resample lenders. ``Both bins, no ratio'' uses up to 12{,}000 of the same loans."+DV)
reno('TEXT',"Per cent of loans, to the dollar. ``In the bin'' is the share of matches whose exact amount lies in the published bin; the others are dropped. The next columns give exact recovery without the ratio, with it, and with the points added. Brackets give 95\\% intervals that resample lenders. The last two columns use the ratio alone."+DV)
reno('TBASE',"Per cent of certified loans, averages over the holdout years, up to 12{,}000 loans per year and category. Lattices are labelled by the steps of values and amounts. The last two rows replace only the learned endings of the loan.")
reno('TLIM',"One-unit loans in counties at the baseline limit. Shares and accuracy in per cent. ``With flag'' adds the published flag as a constraint. ``Recovered'' is the share that the blind model assigns to the same certified loans. ``Public excess share'' is the part of the bin above a log-linear trend through the ten bins below it. The last columns compare the blind posterior of a loan at or below the limit with the flag."+DV)
reno('TFULL',"Per cent of loans, random samples of 60{,}000 per year and category. ``Payers'' are loans with positive points. The last columns use loans with points in the bin of the baseline limit. The flag is not an input."+DV)
reno('TREID',"Per cent of targets that share their tract and bin with another conventional first lien; $k$ counts the candidates. ``Right record'': the target's own record scores highest, with ties split. ``$\\geq$90\\% sure'': one candidate has $w_j\\ge0.9$ in \\eqref{eq:match}. ``Right if sure'' uses the ratio. The fee is not used for certified loans."+DV)
reno('TENT',"Per cent. Conventional loans acquired by Fannie Mae in the year of origination, 8{,}000 per year and category, with habits from the HMDA file of that year. ``Payers'' uses ratio and points for loans with points. ``Right if sure'' uses both fields and loans linked to a certified HMDA record. ``Ratio rounded up'': linked loans whose published value is the HMDA ratio rounded up, among ratios that are not whole. The files of 2019 and 2021 were thinned to every third and sixth record.")
# ---- predictions
r_=lambda v,d=0: f"{pc(min(v),d)}--{pc(max(v),d)}"; ok=lambda v: sum(bool(x) for x in v); H={}
a=[min(RT[y][c]['payers'][k15]['ge90'] for c,_ in C2) for y in HO]; b=[max(RT[y][c]['payers'][k15b]['ge90'] for c,_ in C2) for y in HO]; H[15]=ok(x>=.08 and z<=.02 for x,z in zip(a,b)); allv=[RT[y][c]['payers'][k15]['ge90'] for y in HO for c,_ in C2]
cr=[RT[y][P]['fhlb_credits'] for y in HO]; H[16]=ok(q['ratio+credits']['ge90']>q['ratio']['ge90'] and (q['ratio+credits']['acc90'] or 0)>=.95 for q in cr)
pr=[min(OP[y][s]['0'][f'ratio|{p}']['precision'] or 0 for s in ('fhlb','cert') for p in (.1,.25)) for y in HO]; nz=[max(OP[y][s]['0']['noratio|0.25']['sure'] for s in ('fhlb','cert')) for y in HO]; H[17]=ok(x>=.9 and z==0 for x,z in zip(pr,nz))
ga=[min(OP[y][s][str(er)]['ratio|0']['right']-OP[y][s][str(er)]['noratio|0']['right'] for s in ('fhlb','cert') for er in (50,500,1000)) for y in HO]; H[18]=ok(x>0 for x in ga)
gg=lambda y,W,d: [q for q in BN[y][F]['grid'] if q['W']==W and q['d']==d][0]['exact']; wb=[(gg(y,100000,3),gg(y,10000,1)) for y in HO]; H[19]=ok(x>z and x>=.45 for x,z in wb)
va=[min(BN[y][c][f'value_{s}']['acc90'] for c,_ in C2 for s in ('cert','fhlb')) for y in HO]; H[20]=ok(x>=.95 for x in va)
t0=[max(GR[y][c]['groups']['ltv'][LT[5]]['ratio'] for c,_ in C2) for y in HO]; t1=[min(GR[y][c]['groups']['ltv'][LT[5]]['fee'] for c,_ in C2) for y in HO]; H[21]=ok(x<=.01 and z>=.1 for x,z in zip(t0,t1))
H[22]=ok(max(SY[y,c]['oracle']['exact']-SY[y,c]['learn']['30000']['exact'] for c in (0,1))<=.025 for y in (2018,2020,2022,2024)); H[23]=ok(all(ML[y][c]['ours']['exact']>max(ML[y][c]['forest']['exact'],ML[y][c]['neighbours']['exact']) for c,_ in C2) for y in HO)
print('STAGE 4 PREDICTIONS',H,'| H15',a,b,'| H16',[(q['ratio']['ge90'],q['ratio+credits']['ge90'],q['ratio+credits']['acc90']) for q in cr],'| H17',pr,nz,'| H18',ga,'| H19',wb,'| H20',va,'| H21',t0,t1,'| H22',gap)
# ---- earlier exhibits now used, with shorter texts
import re as _r
def recap(k,cap,lab):
    v=K[k]; i=v.index('\\caption{'); assert v.count('\\caption{')==1; K[k]=v[:i]+f"\\caption{{{cap}}}\\label{{{lab}}}\n\\end{{figure}}"
recap('FEXC','Loans at the conforming limit. Grey bars show the excess of the public bin over its neighbours, blue bars the share recovered at the limit to the dollar with ratio and flag, and red bars the true share among certified loans.','fig:excess')
recap('FRULE','Choosing the step of the published ratio, averages over four years. Panel (a) shows recovery of certified amounts from the ratio, panel (b) the mean absolute error added to the ratio.','fig:rules')
v=K['TUNI']; i=v.index('\\tnote{'); K['TUNI']=v[:i]+"\\tnote{Conventional first-lien loans in 4{,}000 random tracts per year. ``Loans per tract--bin'' is a mean over loans, and ``exact'' means at least 90\\% certainty from the ratio alone. The last column refers to loans that share their bin. $^*$Development year.}\n\\end{table}"
# ---- stage 5: numbers behind the explanations in the results
con=e.m.con; bd=lambda y,c,d: con[y][c]['by_d'][d][1]; share3=lambda y,c: sum(v[0] for k,v in con[y][c]['by_d'].items() if int(k)>=3)/sum(v[0] for v in con[y][c]['by_d'].values())
rg('OMP',(con[y][P]['om'] for y in HO)); rg('OMR',(con[y][F]['om'] for y in HO)); d3=rg('D3F',(bd(y,F,'3') for y in HO)); d2=rg('D2F',(bd(y,F,'2') for y in HO)); assert d3[0]>d2[1]+.1
_w=np.array([con[2025][F]['by_d'][k][0] for k in '23'],float); _w/=_w.sum(); MIX=float(_w@[bd(2018,F,k) for k in '23']); K['MIX18']=pc(MIX,0); K['MIXN']=pc(share3(2018,F),0); K['MIXL']=pc(share3(2025,F),0)
_g=(MIX-con[2018][F]['exact'])/(con[2025][F]['exact']-con[2018][F]['exact']); assert .6<_g<.72,_g   # "about two thirds"
for c,t in C2:
    for k,u in (('none','N'),('ratio','R')): K[f'EQ{u}{t}']=f"{2**mean(lambda y: GR[y][c]['bits'][k]):.0f}"
    q_=[[GR[y][c]['groups']['ltv'][b]['fee']-GR[y][c]['groups']['ltv'][b]['ratio'] for y in HO] for b in (LT[5],LT[4],LT[0])]; K['GE'+t]=pc(np.mean(q_[0]),0); K['GO'+t]=pc(max(np.mean(q_[1]),np.mean(q_[2])),0); assert np.mean(q_[0])>1.8*max(np.mean(q_[1]),np.mean(q_[2]))
_t=lambda k,ys: sum(PO[y][c][k] for y in ys for c,_ in C2); K['W20']=pc(_t('ge90_ratio',(2020,2021))/_t('ge90_ratio',YS),0); K['W20N']=pc(_t('n',(2020,2021))/_t('n',YS),0)
B20,B22=(2020,2021),(2022,2024,2025)
for nm,k,f in (('CB','ratio','bins'),('CN','bothbins','attack'),('CR','ratio','attack')):
    for u,ys in (('A',B22),('Z',B20)): K[nm+u]=pc(np.mean([e.ra(y)[k][e.S][f] for y in ys]),0)
exg=[e.m.exc[y]-e.m.lim[y]['truth']['true_at'] for y in YS]; K['EXG']=pc(max(exg),0); assert sum(v>0 for v in exg)==7
_tr={y:e.m.lim[y]['truth']['true_at'] for y in YS}; K['LEX']=pc(np.mean([abs(e.m.exc[y]-_tr[y]) for y in YS]),0); K['LMF']=pc(np.mean([abs(e.m.lim[y]['at_limit_flag']-_tr[y]) for y in YS]),0)
K['BLPS']=pc(e.av(P,'lattice_1000_50','ge90'),0); K['BFPS']=pc(e.av(P,'full','ge90'),0)
ssy=lambda n,f: float(np.mean([SY[y,c]['learn'][n][f] for y in (2018,2020,2022,2024) for c in (0,1)])); K['TV1']=f"{ssy('1000','tvL'):.2f}"; K['TV2']=f"{ssy('100000','tvL'):.2f}"; K['TVG']=pc(ssy('100000','exact')-ssy('1000','exact'),0)
RFf=[e.J(f'full_{y}') for y in HO]
for c,t in C2: rg('FR'+t,(v[c]['ratio']['ge90'] for v in RFf)); rg('FP'+t,(v[c]['ratio+points']['ge90'] for v in RFf))
K['MLGP']=pc(np.mean([a_-max(b_,c_) for a_,b_,c_ in zip(ml(P,'ours','exact'),ml(P,'forest','exact'),ml(P,'neighbours','exact'))]),0); K['MLGR']=pc(np.mean([a_-max(b_,c_) for a_,b_,c_ in zip(ml(F,'ours','exact'),ml(F,'forest','exact'),ml(F,'neighbours','exact'))]),0)
ck=[con[y][P]['exact']<X_e for y,X_e in ((y,e.X[y][P]['exact']) for y in HO)]; assert all(ck)   # purchases: external recovery higher in every year
_c=K['FSCHEM']; _i=_c.index('leaves'); assert 'leaves 674 pairs' in _c and ' 58 with one decimal, 5 with two, and 1 with three' in _c
recap('FSCHEM','Four versions of one published ratio, for the loan of the introduction. The square holds every pair of amounts that the two bins allow. On the lattice of \\$1{,}000 and \\$50 the ratio leaves 674 pairs when it is rounded to a whole per cent, 58 with one decimal, 5 with two, and 1 with three. Every tenth loan amount is drawn.','fig:schematic')
recap('FLAW','The counting law of Proposition~\\ref{prop:count} in simulations, 4{,}000 loans per point. Lattices are labelled by the steps of values and amounts. Panel (a) plots the mean number of impostors against the area formula. Panel (b) gives the accuracy of an attacker who guesses among the remaining pairs.','fig:law')
recap('FCAL','Two checks of the blind posterior, pooled over the holdout years. Panel (a) compares the stated probability of the best amount with the share that is right. Panel (b) reports how often the points of all lenders are a multiple of 1/8 per cent of the recovered amount, to the cent, and of an amount \\$1{,}000 to \\$3{,}000 away.','fig:calibration')
recap('FLIM','What one public bin hides. Each panel is the bin that contains the baseline conforming limit of its year. Blue bars show the recovered distribution in steps of \\$100, omitting those below 0.2\\%. The pale line marks the legal limit, which the model is not told. Horizontal axes in \\$ thousand.','fig:limits')
recap('FREID','Re-identification of FHLBank loans from tract, year, and exact amount. Panel (a) pools the holdout years and shows how often the right record scores highest; ``Chance\'\' is one over the number of candidates. Panel (b) shows the share of targets for which the adversary is at least 90\\% sure.','fig:reid')
recap('FHAB','What the attack learns without labels. Share of loans by the last four digits of the amount, in whole thousands: exact amounts of FHLBank loans (grey) and habits inferred from binned HMDA records (coloured). Averages over the holdout years.','fig:habits')
# ---- rows of the prediction table, H15--H23
hr=lambda n,t,out,k,tot=7: f"H{n} & {t} & {out} & {H[k]} of {tot} \\\\"
AF=[ML[y][c]['ours']['exact']-max(ML[y][c]['forest']['exact'],ML[y][c]['neighbours']['exact']) for y in HO for c,_ in C2]; al3=[RT[y][c]['payers'][k15b]['ge90'] for y in HO for c,_ in C2]
rows4=[r'\midrule',hr(15,'Ratio and points coarse: $\\geq$8\\% exposed by origination charges, $\\leq$2\\% if these are coarse too',f"{r_(allv)}\\%; $\\leq${pc(max(al3),1)}\\%",15),
 hr(16,'Lender credits expose more purchases, $\\geq$95\\% right',f"{r_([q['ratio']['ge90'] for q in cr])}\\% to {r_([q['ratio+credits']['ge90'] for q in cr])}\\%, {r_([q['ratio+credits']['acc90'] or 0 for q in cr])}\\% right",16),
 hr(17,'Absent with probability 0.10 or 0.25: records named with precision $\\geq$0.90, none without ratio',f"precision $\\geq${min(pr):.2f}; {pc(max(nz),1)}\\%",17),
 hr(18,'Amount known to \\$50--\\$1{,}000: ratio finds the record more often',f"by {pc(min(ga),0)} points or more",18),
 hr(19,'\\$100{,}000 bins: refinances $\\geq$45\\% exact, above one decimal',f"{r_([x for x,_ in wb])}\\% v.\\ {r_([z for _,z in wb])}\\%",19),
 hr(20,'Home values at $\\geq$90\\% certainty are $\\geq$95\\% right',f"{r_(va,1)}\\%",20),
 hr(21,'Ratio of exactly 80\\%: $\\leq$1\\% exposed, $\\geq$10\\% with points',f"$\\leq${pc(max(t0),1)}\\%; $\\geq${pc(min(t1),0)}\\%",21),
 hr(22,'Synthetic files: within 2.5 points of the known habits',f"gap $\\leq${pc(max(gap),1)} points",22,4),
 hr(23,'More exact amounts than forest and neighbours',f"by {pc(min(AF),0)}--{pc(max(AF),0)} points",23)]
cap='Ranges are over the holdout years; P denotes purchases and R refinances. H1--H7 were fixed before any of these files was opened, H8--H14 and H15--H23 after the earlier tests and before their own. H7 was stated for all loans, and the row reports refinances. H14 was run for 2019, 2021, 2024 and 2025, H22 for 2018, 2020, 2022 and 2024. Section~\\ref{sec:discussion} discusses the missed predictions.'
table('THYP','Predictions with thresholds, and their outcomes.','tab:hyp','@{}lp{6.0cm}p{4.0cm}l@{}',r'& Prediction & Outcome & Holds in \\',e.rows+rows4,cap,size='\\scriptsize')
MISS={k:v for k,v in H.items() if v<(4 if k==22 else 7)}; print('MISSED',MISS)
assert MISS=={22:3} and .0255<SY[2018,1]['oracle']['exact']-SY[2018,1]['learn']['30000']['exact']<.0265  # sentence below is written for this outcome
K['MISS4']='On the synthetic refinances of 2018 the gap to the known habits was 2.6 points, just above the threshold of 2.5. '
if __name__=='__main__': print(' | '.join(f'{k}={v}' for k,v in K.items() if len(v)<40 and k not in e.m.K or k[:2] in ('XN','XA')))
