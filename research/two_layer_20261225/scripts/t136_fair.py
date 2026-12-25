"""T136: sixteen general measures, for any text laid on the manuscript's lines. measure(sides, ref) -> list of 16.   sides: [[line of words,...],...] in layout order; ref: the book to be matched, same layout (its other half trains 1 and 8).
 1 surprise      bits a letter under a five-letter chain learnt on the other half of the book to be matched
 2 letter+3      bits between a letter and the one three on in the word (less the bias of small counts)
 3 fresh letters share of a word's letters that have not stood in it before (words of 4 letters or more)
 4 length, first bits between a word's length and its first letter
 5 neighbours    share of different words with another one letter away (change, add or drop)
 6 common, near  rank correlation of how often a word comes and how many such neighbours it has
 7 growth        log2 of different words in the whole over the mean of its two halves in reading order
 8 known words   share of running words that also stand in the other half of the book to be matched
 9 next word     bits the 60 commonest words of the book (rest lumped) tell about the next in the line, less shuffled lines
10 clustering    mean of (sd-mean)/(sd+mean) of the gaps of the text's own 50 commonest words
11 parts         bits a word tells about which of 32 equal parts it stands in, less shuffled text
12 company       correlation of the log counts of neighbouring words in a line
13 first lines   bits between a letter and standing in the first line of a paragraph (first word of every line left out)
14 second word   mean length of the first word of a line less that of the second (lines that do not start a paragraph)
15 next side     likeness of next-door sides of a section less that of sides four or more apart
16 full lines    correlation within a side of a line's number of words and their mean length"""
import csv,re,math,random,collections,numpy as np
C=collections.Counter; B='/home/claude/fresh_20261223/'
LAY=list(csv.DictReader(open(B+'review_v1/pack1/texts/layout.tsv'),delimiter='\t')); SIDES=[]
for r in LAY:
    if r['line']=='1': SIDES.append(dict(folio=re.match(r'f\d+|fRos',r['folio'])[0],section=r['section'],half=int(r['table_half']),para=[]))
    SIDES[-1]['para'].append(r['paragraph_start']=='1')
NAMES='surprise,letter+3,fresh letters,length and first,neighbours,common and near,growth,known words,next word,clustering,parts,company,first lines,second word,next side,full lines'.split(','); FAM=['how a vord is made']*4+['stock of vords']*4+['order of vords']*4+['the page']*4
def mi(p):
    n=sum(p.values()); a=C(); b=C()
    for (x,y),v in p.items(): a[x]+=v; b[y]+=v
    if n==0: return 0.
    return sum(v/n*math.log2(v*n/(a[x]*b[y])) for (x,y),v in p.items())-(len(a)-1)*(len(b)-1)/(2*n*math.log(2))
class Chain:
    def __init__(s,words,N=5):
        s.N=N; s.c=collections.defaultdict(C); s.V=len({x for w in words for x in w})+2
        for w,v in C(words).items():
            t='^'*(N-1)+w+'$'
            for i in range(N-1,len(t)):
                for k in range(N): s.c[t[i-k:i]][t[i]]+=v
    def p(s,h,x):
        if h=='': d=s.c['']; n=sum(d.values()); return (d[x]+1)/(n+s.V)
        d=s.c.get(h)
        if not d: return s.p(h[1:],x)
        n=sum(d.values()); t=len(d); return (d.get(x,0)+t*s.p(h[1:],x))/(n+t)
    def bits(s,words):
        b=n=0
        for w,v in C(words).items():
            t='^'*(s.N-1)+w+'$'
            for i in range(s.N-1,len(t)): b-=v*math.log2(s.p(t[i-s.N+1:i],t[i])); n+=v
        return b/n
class Ref:
    """the book to be matched: chains and word sets of its halves, its 60 commonest words"""
    def __init__(s,sides):
        s.w=[[w for p,S in zip(sides,SIDES) if S['half']==h for l in p for w in l] for h in (0,1)]; s.chain=[Chain(x) for x in s.w]; s.set=[set(x) for x in s.w]; s.top={w for w,_ in C(s.w[0]+s.w[1]).most_common(60)}
def near(types):
    D=collections.defaultdict(set); T=list(types)
    for w in T:
        for i in range(len(w)): D[w[:i]+'*'+w[i+1:]].add(w)      # one letter changed
    n={w:set() for w in T}
    for v in D.values():
        if 1<len(v): [n[w].update(v) for w in v]
    S=set(T)
    for w in T:
        for i in range(len(w)):
            x=w[:i]+w[i+1:]
            if x in S and x!=w: n[w].add(x); n[x].add(w)         # one letter dropped or added
    return {w:len(v-{w}) for w,v in n.items()}
def ranks(x):
    x=np.asarray(x,float); u,i,c=np.unique(x,return_inverse=True,return_counts=True); e=np.cumsum(c); return (e-(c-1)/2)[i]
def cor(a,b):
    a=np.asarray(a,float); b=np.asarray(b,float); a=a-a.mean(); b=b-b.mean(); d=math.sqrt((a*a).sum()*(b*b).sum()); return float((a*b).sum()/d) if d else 0.
def measure(sides,ref,pick=None,seed=0):
    """pick: indices of the sides to use (None = all)"""
    R=random.Random(seed); I=range(len(SIDES)) if pick is None else sorted(pick); L=[(l,k,y) for k in I for y,l in enumerate(sides[k])]; W=[w for l,_,_ in L for w in l]; c=C(W); n=len(W); o=[]
    hw=[[w for l,k,_ in L if SIDES[k]['half']==h for w in l] for h in (0,1)]
    o.append(sum(ref.chain[1-h].bits(hw[h])*len(hw[h]) for h in (0,1) if hw[h])/n)
    p=C(); q=C(); fr=ft=0
    for w,v in c.items():
        for i in range(len(w)-3): p[w[i],w[i+3]]+=v
        q[min(len(w),12),w[0]]+=v
        if len(w)>=4: fr+=v*len(set(w)); ft+=v*len(w)
    o+= [mi(p),fr/ft,mi(q)]
    N=near(c); T=list(c); o+=[sum(N[w]>0 for w in T)/len(T),cor(ranks([c[w] for w in T]),ranks([N[w] for w in T]))]
    m=n//2; o.append(math.log2(len(c)/((len(set(W[:m]))+len(set(W[m:])))/2)))
    o.append(sum(w in ref.set[1-h] for h in (0,1) for w in hw[h])/n)
    z=[[w if w in ref.top else '*' for w in l] for l,_,_ in L if len(l)>1]; f=lambda X:mi(C((a,b) for l in X for a,b in zip(l,l[1:]))); o.append(f(z)-sum(f([R.sample(l,len(l)) for l in z]) for _ in range(3))/3)
    g=[]; pos=collections.defaultdict(list); top={w for w,_ in c.most_common(50)}
    for i,w in enumerate(W):
        if w in top: pos[w].append(i)
    for v in pos.values():
        d=np.diff(v)
        if len(d)>4: s,u=d.std(),d.mean(); g.append((s-u)/(s+u))
    o.append(float(np.mean(g)))
    ids={w:i for i,w in enumerate(c)}; a=np.array([ids[w] for w in W]); part=np.arange(n)*32//n; K=len(ids); cn=np.bincount(a,minlength=K)/n
    def I32(x): t=np.bincount(x*32+part,minlength=K*32).reshape(K,32)/n; pp=t.sum(0); nzr,nzc=np.nonzero(t); v=t[nzr,nzc]; return float((v*np.log2(v/(cn[nzr]*pp[nzc]))).sum())
    rg=np.random.default_rng(seed); o.append(I32(a)-np.mean([I32(rg.permutation(a)) for _ in range(3)]))
    lc={w:math.log(v) for w,v in c.items()}; pr=[(lc[a_],lc[b_]) for l,_,_ in L for a_,b_ in zip(l,l[1:])]; o.append(cor([x for x,_ in pr],[y for _,y in pr]))
    t=C(); fst={}
    for k in I:
        cur=False; P=SIDES[k]['para']; two=[False]*len(P)
        st=[y for y,x in enumerate(P) if x]+[len(P)]
        for y0,y1 in zip(st,st[1:]):
            if y1-y0>1:
                for y in range(y0,y1):
                    for w in sides[k][y][1:]:
                        for x in w: t[x,y==y0]+=1
    o.append(mi(t))
    d1=[len(l[0])-len(l[1]) for l,k,y in L if len(l)>2 and not SIDES[k]['para'][y]]; o.append(float(np.mean(d1)))
    V={}; 
    for k in I:
        v=C(w for l in sides[k] for w in l)
        if sum(v.values())>=40: s=math.sqrt(sum(v.values())); V[k]={w:math.sqrt(x)/s for w,x in v.items()}
    by=collections.defaultdict(list); [by[SIDES[k]['section']].append(k) for k in V]; nd=[]; fa=[]
    for ks in by.values():
        for i,x in enumerate(ks):
            for j in range(i+1,len(ks)):
                gap=ks[j]-x
                if gap==1 or gap>=4: a_,b_=(V[x],V[ks[j]]) if len(V[x])<len(V[ks[j]]) else (V[ks[j]],V[x]); (nd if gap==1 else fa).append(sum(u*b_.get(w,0) for w,u in a_.items()))
    o.append(float(np.mean(nd)-np.mean(fa)) if nd and fa else 0.)
    x=[];y_=[]
    for k in I:
        r=[(len(l),sum(map(len,l))/len(l)) for l in sides[k] if len(l)>=3]
        if len(r)>3: a1=np.mean([u for u,_ in r]); a2=np.mean([u for _,u in r]); x+=[u-a1 for u,_ in r]; y_+=[u-a2 for _,u in r]
    o.append(cor(x,y_)); return o
def unit(book,ref,n=40,seed=5):
    """how far a measure would move by chance for the whole book: half the rms difference of random halves by folio"""
    fo=sorted({S['folio'] for S in SIDES}); R=random.Random(seed); D=[]
    for _ in range(n):
        q=fo[:]; R.shuffle(q); A=set(q[::2]); a=[k for k,S in enumerate(SIDES) if S['folio'] in A]; b=[k for k in range(len(SIDES)) if k not in set(a)]; D.append(np.array(measure(book,ref,a))-np.array(measure(book,ref,b)))
    return np.sqrt((np.array(D)**2).mean(0))/2
def compare(m,s,A,Bb):
    """A, Bb: arrays texts x 16. returns wins, losses for A, and the row by row verdicts"""
    dA,dB=np.abs(A-m),np.abs(Bb-m); g=dB.mean(0)-dA.mean(0); sd=np.hypot(dA.std(0,ddof=1),dB.std(0,ddof=1)); v=np.where((g>=2*sd)&(g>=s),1,np.where((-g>=2*sd)&(-g>=s),-1,0)); return int((v>0).sum()),int((v<0).sum()),v,g,sd
def verdict(w,l): return 'HOLDS' if w-l>=4 and l<=w/2 else 'FAILS' if l>=w else 'UNDECIDED'
