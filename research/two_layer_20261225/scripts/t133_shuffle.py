"""T133 (d): shuffle the clean vords inside each section, keeping line lengths, manuscript included; then the 42 measures. Texts from review pack 1."""
import csv,re,random,os,collections,sys
P='/home/claude/fresh_20261223/review_v1/pack1/texts/'; O=sys.argv[1]; OK=re.compile('[a-wyz]+'); L=list(csv.DictReader(open(P+'layout.tsv'),delimiter='\t')); J=[]
def put(n,p,seed):
    R=random.Random(seed); T=[[w for w in l.split() if OK.fullmatch(w)] for l in open(p).read().split('\n')[:len(L)]]; B=collections.defaultdict(list)
    for r,l in zip(L,T): B[r['section']]+=l
    for b in B.values(): R.shuffle(b)
    J.append((n,'\n'.join(' '.join(B[r['section']].pop() for _ in l) for r,l in zip(L,T) if l)+'\n'))
for i in range(10): put(f'ms - {i:02d}',P+'manuscript.txt',7000+i)
for a,s in enumerate(('build','naibbe_published','naibbe_A_recipe','naibbe_refitted','dealt_by_place')):
    for i,f in enumerate(sorted(os.listdir(P+s))): put(f'{s} - {f[:2]}',P+f'{s}/{f}',7100+100*a+i)
for k in (0,1):
    os.makedirs(f'{O}/r{k}',exist_ok=True)
    for n,t in J[k::2]: open(f'{O}/r{k}/{n}.txt','w').write(t)
print(len(J))
