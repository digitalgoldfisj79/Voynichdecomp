"""T96: stricter null for turns, and order in other parts of the vord. arg: section"""
import sys
exec(open('/home/claude/fresh_20261223/scripts/t96_order.py').read().split("KEYS=['next'")[0])
def flat(P): return [[(e,t,j) for _,l in [ln] for j,(e,t) in enumerate(l)] for pg in P for ln in pg]
def classed(P,cl):
    """observed and null: endings swapped only among vords of the same class on the same page"""
    def L(Q): return [(cl(j,l[j][1]),l[j][0],l[j+1][0]) for pg in Q for _,l in pg for j in range(len(l)-1)]
    o=mi_(L(P)); t=[]
    for _ in range(NN):
        Q=[]
        for pg in P:
            g=collections.defaultdict(list)
            for _,l in pg:
                for j,(e,x) in enumerate(l): g[cl(j,x)].append(e)
            for v in g.values(): R_.shuffle(v)
            Q.append([(p,[(g[cl(j,x)].pop(),x) for j,(e,x) in enumerate(l)]) for p,l in pg])
        t.append(mi_(L(Q)))
    return o-np.mean(t),np.std(t,ddof=1)
def parts(W):
    V=[[((split(w)[0] if split(w)[1] else w) if re.fullmatch('[a-wyz]+',w) else '?',en(w),glyphs(w)[0] if re.fullmatch('[a-wyz]+',w) else '?') for w in l][1:-1] for pg in W for l in pg]; V=[l for l in V if len(l)>1]
    F={'ending>ending':(1,1),'front>front':(0,0),'first glyph>first glyph':(2,2),'ending>front':(1,0),'front>ending':(0,1)}; f=lambda V,a,b:mi_([(0,x[a],y[b]) for l in V for x,y in zip(l,l[1:])]); T=collections.defaultdict(list)
    for _ in range(NN):
        S=[R_.sample(l,len(l)) for l in V]; [T[k].append(f(S,*ab)) for k,ab in F.items()]
    return {k:(f(V,*ab)-np.mean(T[k]),np.std(T[k],ddof=1)) for k,ab in F.items()}
CL={'all':lambda j,x:0,'tall':lambda j,x:x,**{f'K{K}':(lambda j,x,K=K:j%K) for K in range(2,7)}}
for n,G in [(r,[text(p) for p in sorted(glob.glob(BASE+f'work/t96_txt/{SEC_}@{r}_medium78_f1 - 0*.txt'))[:2]]) for r in('across','strip3','tall1')]+[('Naibbe',[text(p) for p in sorted(glob.glob(BASE+f'work/t90_txt/{SEC_}_his - 0*.txt'))[:2]]),('MANUSCRIPT',[MSB])]:
    NN=100 if n=='MANUSCRIPT' else 15; Z=[{k:classed(pages(W),c) for k,c in CL.items()} for W in G]; Y=[parts(W) for W in G]; f=lambda A,k:f"{k}:{np.mean([a[k][0] for a in A]):+.3f}({np.mean([a[k][0]/a[k][1] for a in A]):+.1f})"
    print(f"{SEC_:8s} {n:10s} same-class null | "+' '.join(f(Z,k) for k in CL)+'\n'+' '*20+'parts | '+' '.join(f(Y,k) for k in Y[0]),flush=True)
