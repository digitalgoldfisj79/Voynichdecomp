"""T93: are e/ee/eee and i/ii/iii a count? args: none. Manuscript run lengths and what predicts them; German counted-word ceiling."""
import sys, re, collections, pickle, random, csv, numpy as np
B='/home/claude/fresh_20261223/'; sys.path.insert(0,B+'scripts'); import t52_zl3b as Z; PG=Z.parse()
S={'herbalA':('H','A'),'herbalB':('H','B'),'bathing':('B','B'),'stars':('S','B'),'textB':('T','B'),'pharma':('P','A')}; V={}
for s,(i,l) in S.items(): V[s]=[[x for q in lo['segs'] for w in q for x in w.split(',') if re.fullmatch('[a-z]+',x)] for p in PG.values() if p['I']==i and p['L']==l for lo in p['loci'] if lo['type']=='P']
V['all six']=[l for s in S for l in V[s]]; rows=[]; rnd=random.Random(93)
def runs(L,c):      # (length, glyph before, glyph after); benches kept whole
    out=[]
    for ln in L:
        for w in ln:
            for m in re.finditer(c+'+',w): a=w[:m.start()]; b=w[m.end():]; out.append((len(m.group()),a[-2:] if a[-2:] in('ch','sh') else a[-1:] or '^',b[:2] if b[:2] in('ch','sh') else b[:1] or '$'))
    return out
def pred(R):      # held-out: learn commonest length for each pair of neighbours on one half, score on the other
    ok=base=n=0
    for h in(0,1):
        tr=[r for i,r in enumerate(R) if i%2!=h]; te=[r for i,r in enumerate(R) if i%2==h]; g=collections.defaultdict(collections.Counter); [g[r[1:]].update([r[0]]) for r in tr]; top=collections.Counter(r[0] for r in tr).most_common(1)[0][0]
        for r in te: ok+=(g[r[1:]].most_common(1)[0][0] if r[1:] in g else top)==r[0]; base+=top==r[0]; n+=1
    return ok/n,base/n
print('MANUSCRIPT')
for s,L in V.items():
    nv=sum(map(len,L))
    for c in 'ei':
        R=runs(L,c); k=collections.Counter(r[0] for r in R); n=len(R); p,b=pred(R); sh=[]
        for _ in range(20): q=[r[0] for r in R]; rnd.shuffle(q); sh.append(pred([(a,*r[1:]) for a,r in zip(q,R)])[0])
        ms=(n-k[1])/n; print(f"{s:8s} {c}: runs {n} in {nv} vords | once {k[1]/n:.1%} twice {k[2]/n:.1%} three {k[3]/n:.1%} four+ {sum(v for a,v in k.items() if a>3)/n:.1%} | more than one {ms:.1%} (of all vords {(n-k[1])/nv:.1%}) | length predicted by neighbours {p:.1%}, always the commonest {b:.1%}, neighbours shuffled {np.mean(sh):.1%} (SD {np.std(sh,ddof=1):.2%})")
        rows.append([s,c,nv,n]+[k[a] for a in(1,2,3)]+[sum(v for a,v in k.items() if a>3)]+[round(x,4) for x in(ms,(n-k[1])/nv,p,b,np.mean(sh),np.std(sh,ddof=1))])
R=runs(V['all six'],'e'); g=collections.defaultdict(collections.Counter); [g[r[1:]].update([r[0]]) for r in R]
print('\ne-runs by neighbours:'); [print(f"  {a}_{b}: "+' '.join(f'{x}:{c[x]}' for x in sorted(c))) for (a,b),c in sorted(g.items(),key=lambda z:-sum(z[1].values()))[:16]]
R=runs(V['all six'],'i'); g=collections.defaultdict(collections.Counter); [g[r[1:]].update([r[0]]) for r in R]
print('i-runs by neighbours:'); [print(f"  {a}_{b}: "+' '.join(f'{x}:{c[x]}' for x in sorted(c))) for (a,b),c in sorted(g.items(),key=lambda z:-sum(z[1].values()))[:10]]
print('\nGERMAN'); X=pickle.load(open(B+'work/t92_counts.pkl','rb')); CON=('noun','verb','adj'); NUM={'zwei':2,'drei':3,'vier':4,'fünf':5,'sechs':6,'sieben':7,'acht':8,'neun':9,'zehn':10,'zweimal':2,'dreimal':3,'zwir':2,'zwier':2,'zwirund':2}
rom=re.compile(r'^(i{0,3}[ij]|[ij]*v[ij]*|x[ivxj]*)$')
def num(l,p,w):
    w=w.lower()
    if l in NUM: return NUM[l]
    if rom.match(w) and w not in('i','v','x','j') : t=w.replace('j','i'); return {'ii':2,'iii':3,'iiii':4,'iv':4}.get(t,9)
    return 9 if p=='number' and l not in('ein','erste','dritte','zweite','ander','vierte') else 0
for k,o in X.items():
    N=[num(*z) for z in o]; I=[i for i,z in enumerate(o) if z[1] in CON]; nr=[i for i in I if any(N[max(0,i-3):i+4])]; d=sum(o[a][0]==o[b][0] for a,b in zip(I,I[1:])); q=collections.Counter(n for n in N if n); tight=sum(1 for i in I if i and N[i-1]); mal=sum(1 for z in o if re.fullmatch(r'(zwei|zway|drei|dry|dreu|drew|vier)?(mal|mol|stund|stunt|male|maln|werb|warb)',z[2].lower()))
    print(f"  {k:18s} counted or repeated {(len(nr)+d)/len(I):.1%} (number within 3 words {len(nr)/len(I):.1%}, number just before {tight/len(I):.1%}, same word twice running {d/len(I):.1%}) | numbers: two {q[2]} three {q[3]} four {q[4]} other {sum(v for a,v in q.items() if a not in(2,3,4))} | words for 'times' {mal}"); rows.append(['German: '+k,'counted or repeated','',len(I)]+[q[2],q[3],q[4],'']+[round((len(nr)+d)/len(I),4)])
csv.writer(open(B+'T93_repeat_letters.csv','w')).writerows([['text','letter','vords','runs (German: content words)','once (German: two)','twice (German: three)','three times (German: four)','four or more','share more than one (German: counted or repeated)','as share of all vords','length predicted by neighbours','always the commonest length','neighbours shuffled','SD of shuffle']]+rows)
