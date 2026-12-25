"""T119: the T116 tables for one of Ed's sections. python3 t119_tables.py SEC -> work/t119_SEC.json"""
import sys,os,json; NEW=sys.argv[1]; OLD=dict(baths='bathing',herbalA='herbalA',herbalB='herbalB',pharma='pharma').get(NEW,'stars'); os.environ['SECN']=OLD; NEWLISTS=True; PF_ROW='other'; BASE_='/home/claude/fresh_20261223/'; exec(open(BASE_+'scripts/t116_lib.py').read())
import t119_sections as Q
L_=Q.lay()[0][NEW]
FX={'siech':('siech','adj'),'lewe':('löwe','noun')}; T9['Nature c1350']=[(*FX[r.lower()],r) if r.lower() in FX else (l,p,r) for l,p,r in T9['Nature c1350']]
if NEW in('rosettes','text','zodiac'): HL=[L_[0::2],L_[1::2]]
else: fo=sorted({FOL(f) for f,_ in L_},key=lambda x:int(x[1:])); hh={x:i%2 for i,x in enumerate(fo)}; HL=[[p for p in L_ if hh[FOL(p[0])]==i] for i in (0,1)]
NB=dict(astro=['Mainau c1400','Practica 1496'],zodiac=['Health 1443'],rosettes=['Mainau c1400','Nature c1350']); BOOK={0:NB[NEW]} if NEW in NB else BOOK; CACHE.clear(); UU.clear()
if NEW=='herbalB':   # f65v is new: put it on the written side, so the T116 halves and the printed table sheet stay as they were
    w65=[p for p in L_ if p[0]=='f65v']; L2=[p for p in L_ if p[0]!='f65v']; fo=sorted({FOL(f) for f,_ in L2},key=lambda x:int(x[1:])); hh={x:i%2 for i,x in enumerate(fo)}; HL=[[p for p in L2 if hh[FOL(p[0])]==0]+w65,[p for p in L2 if hh[FOL(p[0])]==1]]
o=dict(o,n=60); o=dict(o,n=min(60,len(tables(0,o)[1]),len(tables(1,o)[1]))); CACHE.clear(); UU.clear()
SQ=seqs(o['words'],o['n']); WL={}
for g,bs in BOOK.items():
    c=collections.Counter(); q={b:[l for l,p,_ in T9[b] if p in('noun','verb','adj')] for b in bs}
    for b in bs: c.update({w:x/len(q[b])/len(bs) for w,x in cnt(q[b]).items()})
    WL[str(g)]=[w for w,_ in c.most_common(o['n'])]
out=dict(sec=NEW,groups=sorted({str(grp(f)) for h in (0,1) for f,_ in HL[h]}),books={str(k):v for k,v in BOOK.items()},n=o['n'],words=WL,seq={str(g):[list(map(int,b)) for b in v] for g,v in SQ.items()},halves=[])
for h in (0,1):
    res,strip,ft,bt,oj,cj,cells=tables(h,o); out['halves'].append(dict(fillers=list(res),strip=list(strip),ft=ft,bare=cj,cells=cells,fronts={f'{r}|{k}':[d[t] for t in range(18)] for (r,k),d in bt.items() if r!='any'},counted=sum(len(l) for _,ls in HL[1-h] for _,l in ls),pages=[(f,str(grp(f)),[(int(bool(p)),len(l)) for p,l in ls],[' '.join(l) for _,l in ls]) for f,ls in HL[h]]))
json.dump(out,open(BASE_+f'work/t119_{NEW}.json','w')); same=''
if NEW in('herbalA','pharma','stars'):
    a=json.load(open(f'/home/claude/sim/build/sec_{OLD}.json'))['halves']; same='| same as T116: '+str(all(json.dumps([x[k] for k in('fillers','strip','ft','bare','fronts')])==json.dumps([y[k] for k in('fillers','strip','ft','bare','fronts')]) for x,y in zip(a,out['halves'])))
print(f"{Q.NAMES[NEW]:20s} words {o['n']} endings {[len(h['strip']) for h in out['halves']]} entries {[h['cells'] for h in out['halves']]} counted on {[h['counted'] for h in out['halves']]} vords rows {len(out['halves'][0]['fronts'])} {len(out['halves'][1]['fronts'])}",same)
