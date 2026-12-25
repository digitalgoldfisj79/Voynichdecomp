"""bound on T96: is the link between neighbouring endings carried by cut-up vords? whole = has a front, three glyphs or more, not daiin"""
import os,sys; NAME_=sys.argv[1]; os.environ['SECN']=NAME_
exec(open('/home/claude/fresh_20261223/scripts/t96_inner.py').read().split("KEYS=['next'")[0])
def whole(w): return bool(re.fullmatch('[a-wyz]+',w)) and len(w)>2 and bool(split(w)[0]) and w!='daiin'
def seqs(W,only): return [[(en(w) if (not only or whole(w)) else None) for w in l] for pg in W for l in pg]
def order(W,only,N=100):
    L=seqs(W,only); f=lambda L:mi_([(0,a,b) for l in L for a,b in zip(l[1:-1],l[2:-1]) if a is not None and b is not None]); o=f(L); T=[]
    for _ in range(N):
        Q=[]
        for l in L:
            ix=[j for j in range(1,len(l)-1) if l[j] is not None]; v=[l[j] for j in ix]; R_.shuffle(v); q=l[:]
            for j,x in zip(ix,v): q[j]=x
            Q.append(q)
        T.append(f(Q))
    return o-np.mean(T),np.std(T,ddof=1)
a,b=order(MSB,0),order(MSB,1); B_=[order(text(p),k,20)[0] for k in(0,1) for p in sorted(glob.glob(BASE+f'work/t96_txt/{NAME_}@tall1_medium78_f1 - 0*.txt'))[:3]]; h=len(B_)//2
print(f"{NAME_:8s} manuscript, all inner vords {a[0]:+.3f} (SD {a[1]:.3f}, {a[0]/a[1]:+.1f}) | whole vords only {b[0]:+.3f} (SD {b[1]:.3f}, {b[0]/b[1]:+.1f}) || our build all {np.mean(B_[:h]):+.3f} whole {np.mean(B_[h:]):+.3f}")
