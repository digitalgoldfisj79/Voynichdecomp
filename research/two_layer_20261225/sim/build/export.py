"""T118: everything the page needs for one section. python3 export.py SEC -> sec_SEC.json"""
import sys,os,json; sec=sys.argv[1]; os.environ['SECN']=sec; NEWLISTS=True; PF_ROW='other'; BASE_='/home/claude/fresh_20261223/'; exec(open(BASE_+'scripts/t116_lib.py').read())
SQ=seqs(o['words'],o['n']); out=dict(sec=sec,groups=sorted({str(grp(f)) for h in (0,1) for f,_ in HL[h]}),books={str(k):v for k,v in BOOK.items()},n=o['n'],loc=o['loc'],seq={str(g):[list(map(int,b)) for b in v] for g,v in SQ.items()},halves=[])
P=json.load(open(BASE_+f'work/t116_print_{sec}.json')); out['words']=P['words']
for h in (0,1):
    res,strip,ft,bt,oj,cj,cells=tables(h,o); out['halves'].append(dict(fillers=list(res),strip=list(strip),ft=ft,bare=cj,cells=cells,fronts={f'{r}|{k}':[d[t] for t in range(18)] for (r,k),d in bt.items() if r!='any'},pages=[(f,str(grp(f)),[(int(bool(p)),len(l)) for p,l in ls]) for f,ls in HL[h]]))
assert out['halves'][0]['strip']==P['strip'] and out['halves'][0]['fronts']==P['fronts'] and out['halves'][0]['ft']==P['ft']
json.dump(out,open(f'sec_{sec}.json','w')); print(sec,out['groups'],out['books'],'n',o['n'],'loc',o['loc'],'seq',{g:[len(b) for b in v] for g,v in out['seq'].items()},'strips',[len(h['strip']) for h in out['halves']],'pages',[len(h['pages']) for h in out['halves']],'vords',sum(n for h in out['halves'] for _,_,ls in h['pages'] for _,n in ls))
