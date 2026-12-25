"""T116: the real tables of the best build (T115 'nocontact') for every section. python3 t116_all_tables.py SEC -> work/t116_SEC.json"""
import sys,os,json; sec=sys.argv[1]; os.environ['SECN']=sec
src=open('/home/claude/fresh_20261223/scripts/t115_gen12.py').read().split("\nif __name__")[0].replace("ARGV=list(sys.argv)","ARGV=['x','%s','x']"%sec); exec(src)
o=parse([l for l in open(BASE+'work/t115_final_dials.txt') if l.startswith('nocontact ')][0].split()[1:]); res,strip,ft,bt,oj,cj,cells=tables(0,o)
WL={}
for g,bs in BOOK.items():
    c=collections.Counter(); q={b:[l for l,p,_ in T9[b] if p in('noun','verb','adj')] for b in bs}
    for b in bs: c.update({w:x/len(q[b])/len(bs) for w,x in cnt(q[b]).items()})
    WL[str(g)]=[w for w,_ in c.most_common(o['n'])]
ln=[len([w for w in l if WOK.fullmatch(w)]) for pg in C.PG for l in pg]
# real lines of the section, whole and clean, for setting beside
real=[(f,i,para,l) for f,pg,ps in zip(C.names,C.PG,C.paras) for i,(l,para) in enumerate(zip(pg,ps))]
json.dump(dict(sec=sec,books={str(k):v for k,v in BOOK.items()},words=WL,strip=strip,fillers=res,ft=ft,bare=cj,cells=cells,cells1=tables(1,o)[6],q=[float(x) for x in np.percentile(ln,[25,50,75])],counted_on=[f for f,_ in HL[1]],written_on=[f for f,_ in HL[0]],fronts={f'{r}|{k}':[d[t] for t in sorted(d)] for (r,k),d in bt.items() if r!='any'},real=real,names=C.names),open(BASE+f'work/t116_{sec}.json','w'))
print(sec,'cells',cells,'words',{k:len(v) for k,v in WL.items()},'strip',len(strip),'fillers',res,'bare',cj,'vords a line',np.percentile(ln,[25,50,75]),'fronts',{k:len(v) for k,v in list(bt.items())[:2]},'longest front',max((f for (r,k),d in bt.items() if r!='any' for f in d.values()),key=len))
