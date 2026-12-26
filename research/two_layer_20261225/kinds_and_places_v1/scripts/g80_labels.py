"""T144: labels by the smallest extension, five groups, T90's discriminator"""
import sys,pickle,warnings,csv,collections,random,json; warnings.filterwarnings('ignore'); import numpy as np
B='/home/claude/fresh_20261223/'; sys.argv=['x','x']; src=open(B+'scripts/t61_run.py').read().split("def recipes(g):")[0].replace("STAGE = sys.argv[1]","STAGE = 'x'"); exec(src)
b=open(B+'scripts/t61_run.py').read(); exec("def feat(w)"+b.split("def feat(w)")[1].split("def joins(")[0])
sys.path.insert(0,'/home/claude/gen2/scripts'); import kp,g30_book as K; from g02_look import cut
PL_=kp.places('all'); SG=('k','t','l','kch','tch','ckh','cth')
def label(name):
    v='o'
    for i,(a,b_,c) in enumerate(kp.syllables(name)[:2]):
        t=SG[kp.CON.index(kp.con(a))%7]+PL_['bench'][kp.RHY.index(kp.rhyme(b_,c))]
        if i==0: v+=t
        else:
            w=(v[:-1] if v[-1]=='y' and len(v)>3 else v)+t
            if v[-1]!='o' and kp.n(w)<=7: v=w
    return v
st=K.sources(); u=lambda s,ks:sorted({l for k,l,_,_ in st[s] if k in ks and len(l)>2}); plants=[r['name, folded spelling'] for r in csv.DictReader(open(B+'T100_german_plant_names.csv'))]; star=sorted(set(u('stars',('thing','name','time','body'))+u('astro',('thing','name','time'))))
NM=dict(pharma=plants,bathing=u('baths',('body','thing')),zodiac=star,stars=star,cosmology=star); rng=random.Random(144); GR['cosmology']=[x for x in L if x[1]=='C']; GR['stars']=[x for x in GR['stars'] if x[1]!='C']
OLD=dict(zodiac=.79,bathing=.75,stars=.65,cosmology=.68,pharma=.80); BK=json.load(open('/home/claude/gen2/work/kp_books.json')); SECOF=dict(zodiac=('zodiac',),bathing=('baths',),stars=('astro',),cosmology=('astro','rosettes'),pharma=('pharma',)); rows=[['group','labels','names on the list','score, new','SD','score, T98','ok ot, manuscript','ok ot, new','glyphs ms','glyphs new','different of all, ms','different of all, new','ten commonest text endings: ms labels','ms text','new labels','new text']]; sh=[]
for g in('zodiac','bathing','stars','cosmology','pharma'):
    lab=first(g); n=len(lab); ok2=lambda w:ok(w); S=[]
    for _ in range(40):
        q=NM[g]; z=rng.sample(q,n) if len(q)>=n else [rng.choice(q) for _ in range(n)]; S.append([label(x) for x in z])
    A=[auc1(lab,s,i) for i,s in enumerate(S)]; f=lambda ws:(np.mean([w[:2] in('ok','ot') for w in ws]),np.mean([kp.n(w) for w in ws]),len(set(ws))/len(ws)); m=f(lab); o=np.mean([f(s) for s in S],0)
    ms=[w for i,s in enumerate(K.SEC) if s in SECOF[g] for l in __import__('g12_dev').MS[i] for w in l]; ours=[w for b_ in BK[:5] for i,s in enumerate(K.SEC) if s in SECOF[g] for l in b_[i] for w in l]; E=lambda w:cut(w)[1]
    tm={e for e,_ in collections.Counter(map(E,ms)).most_common(10)}; to={e for e,_ in collections.Counter(map(E,ours)).most_common(10)}; sr=lambda ws,t:np.mean([E(w) in t for w in ws]); q=[sr(lab,tm),sr(ms,tm),sr([w for s in S for w in s],to),sr(ours,to)]
    rows.append([g,n,len(NM[g]),round(np.mean(A),3),round(np.std(A,ddof=1),3),OLD[g]]+[round(float(x),2) for p in zip(m,o) for x in p]+[round(float(x),2) for x in q]); print(*rows[-1],sep=' | '); sh.append((g,lab[:8],S[0][:8]))
print(rows[0]); [print(x) for x in sh]; csv.writer(open('/home/claude/gen2/out/T144_labels.csv','w')).writerows(rows)
