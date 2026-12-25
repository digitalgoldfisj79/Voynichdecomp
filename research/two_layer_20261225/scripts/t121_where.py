import os,sys,json,re; src=open('/home/claude/fresh_20261223/scripts/t117_five.py').read(); head=src[src.index("os.environ['SECN']='stars'"):src.index("ms=five(")]; head=head[:head.index("D={s:")]+head[head.index("\nrg="):]
BASE_='/home/claude/fresh_20261223/'; exec(head); SEC=['herbalA','herbalB','astro','text','zodiac','baths','rosettes','pharma','stars']; ok=lambda pg:[[w for w in l if WOK.fullmatch(w)] for l in pg]
T={s:json.load(open(BASE_+f'work/t119_{s}.json')) for s in SEC}; X=json.load(open('/home/claude/sim/test/t120_books.json'))['all'][:4]
MS=[ok([l.split() for l in tx]) for s in SEC for h in (0,1) for f,_,ls,tx in T[s]['halves'][h]['pages']]; OU=[[ok(p) for s in SEC for h in (0,1) for p in b[s][h]] for b in X]
def parts(PG):
    L=[l for p in PG for l in p if len(l)>4]; pos=lambda i,n:['first','second'][i] if i<2 else 'last' if i==n-1 else 'last but one' if i==n-2 else 'inside'; R=[(pos(i,len(l)),gl(w)[0],gl(w)[-1],len(gl(w))) for l in L for i,w in enumerate(l)]; P=np.array([r[0] for r in R]); F=np.array([r[1] for r in R]); Z=np.array([r[2] for r in R]); o={}
    for q in('first','second','last but one','last'): b=(P==q)|(P=='inside'); o[q]=(MI(P[b],F[b],8),MI(P[b],Z[b],8))
    return o,R
a,Ra=parts(MS); b=[parts(o)[0] for o in OU]
print('bits that tell this place from the inside of the line: first glyph, last glyph'); 
for q in a: print(f'  {q:13s} manuscript {a[q][0]:.3f} {a[q][1]:.3f} | rules {np.mean([x[q][0] for x in b]):.3f} {np.mean([x[q][1] for x in b]):.3f}')
rb=[r for o in OU for r in parts(o)[1]]
for q,k,nm in(('first',1,'opens the line'),('last',2,'closes the line')):
    f=lambda R,z:cnt([r[k] for r in R if r[0]==z]); n=lambda c:{x:v/sum(c.values()) for x,v in c.items()}; A,I,B=n(f(Ra,q)),n(f(Ra,'inside')),n(f(rb,q)); print(nm,'| share: manuscript there / inside / rules there:',', '.join(f"{x} {100*A.get(x,0):.0f}/{100*I.get(x,0):.0f}/{100*B.get(x,0):.0f}" for x in sorted(A,key=lambda x:-abs(A[x]-I.get(x,0)))[:9]))
for q in('first','second','inside','last'): print('mean glyphs',q,'manuscript %.2f rules %.2f'%(np.mean([r[3] for r in Ra if r[0]==q]),np.mean([r[3] for r in rb if r[0]==q])))
