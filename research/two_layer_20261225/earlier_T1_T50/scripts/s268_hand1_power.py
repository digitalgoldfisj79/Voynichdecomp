import sys; sys.argv=['x','none']; exec(compile(open('/home/claude/scripts/s230_q_or_all.py').read().rsplit("if __name__ ==",1)[0],'s230','exec'),globals())
import pickle, collections
one, two, ink = sets(); print('hand 1 spaces in the box key:', len(one), 'pages', len({y['pg'] for y in one}))
rg=np.random.default_rng(1); X4=load4(); CH=pickle.load(open('work/T35/chance.pkl','rb'))['T34']; pool=np.array([CH[x['id']] for x in X4])
def se_of(rows, k=12):
    """planted: chances dealt from language B's, link kept or broken at the dips, on hand 1's own text"""
    X=[dict(pg=y['pg'],L=y['L'],R=y['R'],e=0.0) for y in rows]; f=np.array([x['R'][0] for x in X],dtype=object); oq=np.array([x['R'][0]=='o' or x['R'][:2]==['q','o'] for x in X]); X=[x for x,z in zip(X,oq) if z]; f=f[oq]; pg=np.array([x['pg'] for x in X],dtype=object); by=collections.defaultdict(list); [by[p].append(i) for i,p in enumerate(pg)]; o={}
    for x in X: x['e']=float(rg.normal(0,.3))
    for d in (0,1):
        v=[]
        for _ in range(k):
            pd=rg.choice(pool,len(X)); g=f.copy(); hit=rg.random(len(X))<pd*d
            for p,ix in by.items(): ix=np.array(ix); h=ix[hit[ix]]; g[h]=f[ix[rg.integers(0,len(ix),len(h))]]
            b,se=runf(X,pd,g); v.append(b[1]/b[0])
        o[d]=(np.mean(v),np.std(v))
    return len(X), o
OK={p[0] for p in herbal_pairs()[0]}
for nm, R in (('herbal A, hand 1',[y for y in one if y['pg'] in OK]),('all of hand 1',one)):
    n,o=se_of(R); print(nm,'pages',len({y['pg'] for y in R}),'spaces',len(R),'qo-/o- choices',n,'| slope with nothing lost %+.2f (SD %.2f), all lost %+.2f (SD %.2f) -> %.1f SD apart'%(*o[0],*o[1],(o[0][0]-o[1][0])/max(o[0][1],o[1][1])))
