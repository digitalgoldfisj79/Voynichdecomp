import csv,glob
src=open('/home/claude/fresh_20261223/scripts/t111_v2.py').read().split("\nif __name__")[0]; exec(src); BASE_='/home/claude/fresh_20261223/'; LINE=pickle.load(open(BASE_+'work/t111_line2.pkl','rb'))
g_=glyphs; CUT={'our endings':lambda w:split(w)[1] or '-','last glyph':lambda w:g_(w)[-1],'last two glyphs':lambda w:''.join(g_(w)[-2:]),'last three glyphs':lambda w:''.join(g_(w)[-3:]),'fronts':lambda w:split(w)[0] or '-','whole vords':lambda w:w}
rows=[['cut','section','bunch, ten commonest','bunch, ranks 11-78','ratio','SD (half-size draws)','line','verdict','ratio by folio']]; rr=random.Random(7)
def thin(P,s): return [rr.sample(v,min(len(v),n)) for (_,v),n in zip(P,L2[s])]
VD=collections.defaultdict(dict)
for cn,fn in CUT.items():
    print('##',cn)
    for s,P in PAGES.items():
        full=bunch([[fn(w) for w in v] for _,v in P]); th=[ratio(bunch([[fn(w) for w in v] for v in thin(P,s)])) for _ in range(40)]; F=collections.defaultdict(list); [F[re.match(r'f\d+',f).group(0)].extend(fn(w) for w in v) for f,v in P]; fo=ratio(bunch(list(F.values()))); q=ratio(full); L=LINE[s][0]; v='like content' if q>=L else 'EMPTY'; VD[cn][s]=q>=L
        rows.append([cn,s,round(full[0],3),round(full[1],3),round(q,2),round(float(np.std(th,ddof=1)),2),round(L,2),v,round(fo,2)]); print(f"  {s:9s} commons {full[0]:.3f} rest {full[1]:.3f} ratio {q:.2f} (half-size draws {np.mean(th):.2f}, SD {np.std(th,ddof=1):.2f}) line {L:.2f} 5% point of content {LINE[s][2]:.2f} -> {v} | whole folios {fo:.2f}")
print('\n## which commons bunch most? herbal B, stars, quire 13 (bunch each)')
for s in PAGES:
    pg=[[CUT['our endings'](w) for w in v] for _,v in PAGES[s]]; n=np.array([len(p) for p in pg],float); T=collections.Counter(x for p in pg for x in p); o=[]
    for k,_ in T.most_common(10): c=np.array([p.count(k) for p in pg],float); p_=T[k]/n.sum(); e=n*p_; o.append((k,round(float(((c-e)**2-e*(1-p_)*(1-n/n.sum())).sum()/(e**2).sum()),2)))
    print('  ',s,o)
print('\n## our builds, own tables: ratio'); 
for s,nm in(('herbalB','herbal B'),('stars','stars'),('bathing','quire 13')):
    r_=[]
    for p in sorted(glob.glob(BASE_+f'work/t108_txt/{s}@own - *.txt')):
        w=[CUT['our endings'](x) for x in open(p).read().split()]; l=LAYS[nm]; k=sum(l); f=len(w)/k; pp=pages(w,[int(x*min(f,1)) for x in l]); r_.append(ratio(bunch(pp)))
    print('  ',nm,round(np.mean(r_),2),'SD',round(np.std(r_,ddof=1),2),'line',round(LINE[nm][0],2))
# B labels
def words(secs,types,lang=None): return [x for f,p in _PG.items() if p['I'] in secs and (lang is None or p['L']==lang) for lo in p['loci'] if lo['type'] in types for s in lo['segs'] for w in s for x in w.split(',') if re.fullmatch('[a-wyz]+',x) and len(g_(x))>1]
LB={'pharma':(words('P','L'),words('P','P')),'zodiac':(words('Z','L'),words('Z','CR')),'quire 13':(words('B','L'),words('B','P')),'sky (stars and circles)':(words('AC','L'),words('AC','PCR'))}
print('\n## B. labels: share of the ten commonest TEXT endings'); lb=[['section','labels','text vords','share in text','share in labels','labels / text','SD','commonest text endings']]; rn=np.random.default_rng(3)
for cn in('our endings','last two glyphs','last three glyphs'):
    fn=CUT[cn]
    for s,(l,t) in LB.items():
        a=[fn(w) for w in l]; b=[fn(w) for w in t]; top={k for k,_ in collections.Counter(b).most_common(10)}; x,y=np.array([z in top for z in a]),np.array([z in top for z in b]); R=[rn.choice(x,len(x)).mean()/rn.choice(y,len(y)).mean() for _ in range(2000)]; print(f"  {cn:18s} {s:24s} n {len(a)}/{len(b)} text {y.mean():.2f} labels {x.mean():.2f} ratio {x.mean()/y.mean():.2f} (SD {np.std(R):.2f})"); lb.append([cn+': '+s,len(a),len(b),round(y.mean(),3),round(x.mean(),3),round(x.mean()/y.mean(),2),round(float(np.std(R)),2),' '.join(k for k,_ in collections.Counter(b).most_common(10))])
csv.writer(open(BASE_+'T111_bunching.csv','w')).writerows(rows); csv.writer(open(BASE_+'T111_labels.csv','w')).writerows(lb)
