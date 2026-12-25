"""how much of the manuscript's vord-to-vord contact do the two sentences catch? Take the section's own vords, shuffle them inside each folio side (contact gone, first vords of lines left alone), apply the rule, measure."""
import os,sys; A_=list(sys.argv); sec=A_[1]; os.environ['SECN']=sec
exec(open('/home/claude/fresh_20261223/scripts/t112_lib.py').read()); C=card(sec); g=_r.Random(5)
PG=[[[w for w in l if WOK.fullmatch(w)] for l in pg] for pg in C.PG]
def mi(PG):
    jn=[(gl(a)[-1],gl(b)[0]) for pg in PG for l in pg for a,b in zip(l,l[1:])]; return MI(np.array([a for a,_ in jn]),np.array([b for _,b in jn]))
def rule(prev,w,q=1,a=1):
    p=gl(prev)[-1]
    if q and w.startswith('qo') and p!='y': w=w[1:]
    if q==2 and p=='y' and w.startswith('o') and len(gl(w))>1 and gl(w)[1] in 'kt' : w='q'+w
    if a:
        if w[0]=='a' and p in 'ynl': w='d'+w
        elif w.startswith('da') and p in 'rs': w=w[1:]
    return w
def shuf():
    o=[]
    for pg in PG:
        pool=[w for l in pg for w in l[1:]]; g.shuffle(pool); it=iter(pool); o.append([[l[0]]+[next(it) for _ in l[1:]] if l else [] for l in pg])
    return o
def app(P,**k):
    o=[]
    for pg in P:
        q=[]
        for l in pg:
            n=[]
            for i,w in enumerate(l): n.append(rule(n[-1],w,**k) if i else w)
            q.append(n)
        o.append(q)
    return o
r=lambda f:np.mean([f() for _ in range(4)]); print(f"{sec:8s} manuscript {mi(PG):.3f} | shuffled {r(lambda:mi(shuf())):.3f} | q rule {r(lambda:mi(app(shuf(),q=1,a=0))):.3f} | a rule {r(lambda:mi(app(shuf(),q=0,a=1))):.3f} | both {r(lambda:mi(app(shuf()))):.3f} | both, and q always after y {r(lambda:mi(app(shuf(),q=2))):.3f}")
d=collections.defaultdict(collections.Counter)
for pg in PG:
    for l in pg:
        for a,b in zip(l,l[1:]): d[gl(a)[-1]][gl(b)[0]]+=1
al=collections.Counter(); [al.update(c) for c in d.values()]; N=sum(al.values())
print('   all ',{k:round(100*v/N) for k,v in al.most_common(9)})
for k in('y','n','r','l','s','o'): n=sum(d[k].values()); print('   after',k,n,{x:round(100*d[k][x]/max(n,1)) for x,_ in al.most_common(9)},'da/a',d[k]['d'] and round(sum(1 for pg in PG for l in pg for a,b in zip(l,l[1:]) if gl(a)[-1]==k and b.startswith('da'))/max(1,sum(1 for pg in PG for l in pg for a,b in zip(l,l[1:]) if gl(a)[-1]==k and (b.startswith('da') or b[0]=='a'))),2))
