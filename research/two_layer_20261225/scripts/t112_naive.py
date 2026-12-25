"""third yardstick, no use of our split: first glyph, first two, last glyph, last two, last three. For each: distance of the shares from the manuscript's, lean, bunching of the ten commonest by folio side. 15 numbers, each over the noise of random halves, capped at 10, averaged."""
CUT={'first':lambda g:g[0],'first two':lambda g:''.join(g[:2]),'last':lambda g:g[-1],'last two':lambda g:''.join(g[-2:]),'last three':lambda g:''.join(g[-3:])}
def nraw(PG):
    P=[[gl(w) for l in pg for w in l if WOK.fullmatch(w)] for pg in PG]; return {k:[[f(g) for g in p] for p in P] for k,f in CUT.items()}
class Naive:
    def __init__(s,C,R=24):
        s.m=nraw(C.PG); g=_r.Random(3); fo=sorted({FOL(f) for f in C.names}); X=collections.defaultdict(list)
        for _ in range(R):
            q=fo[:]; g.shuffle(q); A=set(q[::2]); ia=[i for i,f in enumerate(C.names) if FOL(f) in A]; ib=[i for i in range(len(C.names)) if i not in ia]
            for k in CUT:
                a=[s.m[k][i] for i in ia]; b=[s.m[k][i] for i in ib]; fa=[x for p in a for x in p]; fb=[x for p in b for x in p]; X[k,'d'].append(jsx(fa,fb)/2); X[k,'l'].append(tvs(fa,fb)/2**.5); X[k,'b'].append(bunchv(a,0,10)-bunchv(b,0,10))
        s.u={k:max(float(np.std(v))/2**.5 if k[1]=='b' else float(np.mean(v)),1e-3) for k,v in X.items()}
    def z(s,PG):
        r=nraw(PG); o={}
        for k in CUT: fa=[x for p in r[k] for x in p]; fb=[x for p in s.m[k] for x in p]; o[k,'d']=jsx(fa,fb)/s.u[k,'d']; o[k,'l']=tvs(fa,fb)/s.u[k,'l']; o[k,'b']=(bunchv(r[k],0,10)-bunchv(s.m[k],0,10))/s.u[k,'b']
        return o
