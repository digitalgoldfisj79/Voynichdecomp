import io,contextlib
B='/home/claude/fresh_20261223/'; src=open(B+'scripts/t92_counts.py').read().split("X={'GART 1487 full'")[0]; exec(src)
print(T.BOOKS if not isinstance(T.BOOKS,dict) else list(T.BOOKS)[:4]); X=pickle.load(open(B+'work/t92_counts.pkl','rb')); BASE={l for c in F.values() for (l,q) in c if q=='verb'}
import tarfile,html
D_={}; tf=tarfile.open(B+'ext_ref/ReF-v1.0.2.tar.gz','r|gz'); an=re.compile(rb'<tok_anno\b(.*?)</tok_anno>',re.S); at=lambda k:re.compile(rb'<'+k+rb'\s+tag="([^"]*)"'); L_,P_=at(b'lemma'),at(b'pos'); A_=re.compile(rb'\bascii="([^"]*)"')
for m in tf:
    k=m.name.split('/')[-1][:4]
    if m.name.endswith('.xml') and k in('F029','F088'):
        D_[k]=[]
        for b in an.findall(tf.extractfile(m).read()):
            a,l,p=A_.search(b),L_.search(b),P_.search(b); u=lambda x:html.unescape(x.group(1).decode('utf8','replace')).strip() if x else ''
            if a and p and re.search(r'\w',u(a)) and not u(p).startswith('$'): D_[k].append((0,u(a),u(a),u(l),u(p)))
    if len(D_)==2: break
_r=T.rows; T.rows=lambda k:D_[k] if k in D_ else _r(k)
for n,k in(('Practica 1496','F029'),('Mainau c1400','F088')): X[n]=[(*fix(l,p,w,k),w) for l,p,w in tagged(k) if p!='x']; X[n]=[({'mâne':'mond','mânôd':'monat','eritag':'dienstag','pfinztag':'donnerstag'}.get(l,l),p,w) for l,p,w in X[n]]; print(n,len(X[n]),sum(p in('noun','verb','adj') for _,p,_ in X[n]))
X['Health 1443']=[({'mâne':'mond','eritag':'dienstag','pfinztag':'donnerstag'}.get(l,l),p,w) for l,p,w in X['Health 1443']]
pickle.dump(X,open(B+'work/t103_counts.pkl','wb'))

P={}; src={'herbal':('GART 1487 full','Herbal 1511'),'stars':('Health 1443','Practica 1496','Mainau c1400')}
for s,bs in src.items():
    P[s]=collections.Counter()
    for b in bs: q=[l for l,p,_ in X[b] if p in('noun','verb','adj')]; P[s].update({w:n/len(q)/len(bs) for w,n in collections.Counter(q).items()})
    print(s,[w for w,_ in P[s].most_common(78)])
print('shared of 78:',len({w for w,_ in P['herbal'].most_common(78)}&{w for w,_ in P['stars'].most_common(78)}))
import csv; csv.writer(open(B+'T103_word_lists.csv','w')).writerows([['rank','herbal','share','stars','share']]+[[i+1,a[0],round(a[1],4),b[0],round(b[1],4)] for i,(a,b) in enumerate(zip(P['herbal'].most_common(78),P['stars'].most_common(78)))])
