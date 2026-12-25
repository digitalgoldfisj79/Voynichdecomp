"""does reading each throw twice leave a trace? tie of a vord's front with the NEXT vord's ending, inside lines, less the same with the pairs shuffled within each folio side. bits."""
import sys,os; A_=list(sys.argv); sec=A_[1]; os.environ['SECN']=sec
exec(open('/home/claude/fresh_20261223/scripts/t112_lib.py').read()); C=card(sec)
def rd(p):
    L=[l.split() for l in open(p).read().split('\n')]; o=[];i=0
    for pg in C.PG: o.append(L[i:i+len(pg)]); i+=len(pg)
    return o
def ex(PG,g=np.random.default_rng(3)):
    P=[]
    for pi,pg in enumerate(PG):
        for l in pg:
            l=[w for w in l if WOK.fullmatch(w)]; P+=[(pi,sp(a)[0],sp(b)[1]) for a,b in zip(l,l[1:])]
    top=lambda x,n:{k for k,_ in cnt(x).most_common(n)}; F=top([p[1] for p in P],15); E=top([p[2] for p in P],12); a=[p[1] if p[1] in F else '*' for p in P]; b=np.array([p[2] if p[2] in E else '*' for p in P]); pi=np.array([p[0] for p in P]); _,ai=np.unique(a,return_inverse=True); _,bi=np.unique(b,return_inverse=True); m=bi.max()+1
    def mi(b): 
        t=np.bincount(ai*m+b,minlength=(ai.max()+1)*m).reshape(-1,m)/len(b); r=t.sum(1,keepdims=True)*t.sum(0,keepdims=True); k=t>0; return (t[k]*np.log2(t[k]/r[k])).sum()
    N=[]
    idx=[np.where(pi==q)[0] for q in np.unique(pi)]
    for _ in range(60):
        c=bi.copy()
        for q in idx: c[q]=g.permutation(c[q])
        N.append(mi(c))
    return mi(bi)-np.mean(N),np.std(N)
K_=lambda e:('e' if e[:1]=='e' else 'a' if e[:1]=='a' else 'o' if e[:1] in('o','y') else '-')
def ex2(PG):
    """the stricter form: front AND kind of ending against the next ending"""
    return ex([[l for l in pg] for pg in PG])
v,s=ex(C.PG); R=[]
for tag in A_[2:]:
    x=[ex(rd(p))[0] for p in sorted(glob.glob(BASE+f'work/t112_txt/{sec}@{tag} - *.txt'))[:5]]; R.append(f"{tag} {np.mean(x):+.3f}")
print(f"{sec:8s} manuscript {v:+.3f} ({s:.3f}) | "+' | '.join(R))
