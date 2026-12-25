"""T135: texts for the 42 measures from the sides of one half. python3 t135_texts.py HALF OUTDIR arm=file:key ...   ms = manuscript (10 runs)"""
import sys,json,re,csv,os
B='/home/claude/fresh_20261223/'; half,O=sys.argv[1:3]; OK=re.compile('[a-wyz]+'); L=list(csv.DictReader(open(B+'review_v1/pack1/texts/layout.tsv'),delimiter='\t')); HF=[r['table_half'] for r in L if r['line']=='1']; J=[]; seen={}
def put(n,b): J.append((n,'\n'.join(' '.join(w for w in l if OK.fullmatch(w)) for pg,h in zip(b,HF) if h==half for l in pg if any(OK.fullmatch(w) for w in l))+'\n'))
for a in sys.argv[3:]:
    n,p=a.split('='); f,k=p.rsplit(':',1); seen.setdefault(f,json.load(open(f))); X=seen[f][k]
    if n=='ms':
        for i in range(10): put(f'ms - {i:02d}',X)
    else:
        for i,b in enumerate(X): put(f'{n} - {i:02d}',b)
for k in (0,1):
    os.makedirs(f'{O}/r{k}',exist_ok=True)
    for n,t in J[k::2]: open(f'{O}/r{k}/{n}.txt','w').write(t)
print(len(J),'texts')
