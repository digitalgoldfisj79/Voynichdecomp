"""BLIND power check: prints only within-section strength and the null spread, never the cross-section figure"""
exec(open('/home/claude/fresh_20261223/scripts/t102_lib.py').read())
def lean(X,Y,KT=40,DROP=1):
    c=collections.Counter()
    for P in(X,Y): f=collections.Counter(s for p in P for l in p for s in l if s!='?'); n=sum(f.values()); c.update({s:v/n for s,v in f.items()})
    od=[s for s,_ in c.most_common(DROP+KT)[DROP:]]; ix={s:i for i,s in enumerate(od)}; return [[[[ix.get(s,-1) for s in l] for l in p] for p in P] for P in(X,Y)]+[od]
if __name__=='__main__':
    M={s:pickle.load(open(B+f'work/t102_ms_{s}.pkl','rb')) for s in('herbalB','stars','bathing','herbalA','pharma')}; rng=random.Random(5); v=[]
    for a,b in(('herbalB','stars'),('herbalB','bathing'),('stars','bathing'),('herbalA','pharma')):
        X,Y,_=lean(M[a],M[b]); wx=within(X,40,'next',rng,60); wy=within(Y,40,'next',rng,60)
        nx=[]      # what 'within' gives when there is no company at all: shuffle inner endings within lines
        for _ in range(20):
            Q=[[[(it.pop() if s!=-2 else -2) for s in l] for l in p] for p in X for it in [None]] if False else [[rng.sample(l,len(l)) for l in p] for p in X]; nx.append(within(Q,40,'next',rng,8))
        r=compare(X,Y,40,'next',rng,300); print(a,b,f"within {wx:.4f} {wy:.4f} | no-company within ({a}) {np.mean(nx):.4f} SD {np.std(nx):.4f} | null SD of the ratio {r['sd']:.3f}")
        if a!='herbalA': v.append(r['sd'])
    print('null SD of the three-pair mean, if independent: %.3f; if fully tied %.3f'%(np.sqrt(sum(x*x for x in v))/3,np.mean(v)))
