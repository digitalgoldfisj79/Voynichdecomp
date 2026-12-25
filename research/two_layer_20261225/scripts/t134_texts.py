"""T134: the texts of ONE and TWO for the 42 measures: whole (20), by section (10), and whole with vord order shuffled inside sections (20). Same cleaning as T126."""
import json,re,random,os,csv,collections
B='/home/claude/fresh_20261223/'; X=json.load(open(B+'work/t134_books.json')); OK=re.compile('[a-wyz]+'); L=list(csv.DictReader(open(B+'review_v1/pack1/texts/layout.tsv'),delimiter='\t')); S=[r['section'] for r in L if r['line']=='1']
KEY={'Herbal A':'herbalA','Herbal B':'herbalB','Astronomy':'astro','Text and marginalia':'text','Zodiac':'zodiac','Baths':'baths','Rosettes':'rosettes','Pharmaceutical':'pharma','Stars':'stars'}; J=[]
def put(n,lines): J.append((n,'\n'.join(' '.join(l) for l in lines if l)+'\n'))
for a in ('ONE','TWO'):
    for i,b in enumerate(X[a]):
        P=[[[w for w in l if OK.fullmatch(w)] for l in pg] for pg in b]; put(f'whole@{a} - {i:02d}',[l for pg in P for l in pg])
        if i<10:
            for s in KEY: put(f'{KEY[s]}@{a} - {i:02d}',[l for pg,k in zip(P,S) if k==s for l in pg])
        R=random.Random(7600+i+50*(a=='TWO')); bag=collections.defaultdict(list)
        for pg,k in zip(P,S): bag[k]+=[w for l in pg for w in l]
        for v in bag.values(): R.shuffle(v)
        put(f'shuf@{a} - {i:02d}',[[bag[k].pop() for _ in l] for pg,k in zip(P,S) for l in pg])
J.sort(key=lambda x:-len(x[1]))
for k in (0,1):
    os.makedirs(f'/tmp/t134/r{k}',exist_ok=True)
    for n,t in J[k::2]: open(f'/tmp/t134/r{k}/{n}.txt','w').write(t)
print(len(J),'texts')
