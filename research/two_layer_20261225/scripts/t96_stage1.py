"""T96 stage 1, German only: how far does each turn rule hide the order, and what does it do to the ending curve?"""
import sys,pickle,random,collections,math,numpy as np
B='/home/claude/fresh_20261223/'; sys.path.insert(0,B+'scripts'); import t95_slots as SL
X=pickle.load(open(B+'work/t92_counts.pkl','rb')); MP=SL.MED; bk=[[MP[l] for l,p,_ in X[k] if p in('noun','verb','adj') and l in MP] for k in('GART 1487 full','Herbal 1511')]
P=collections.Counter(); [P.update({w:1/len(b)*n for w,n in collections.Counter(b).items()}) for b in bk]; TOP=[w for w,_ in P.most_common(78)]; rk={w:i for i,w in enumerate(TOP)}; bk=[[rk[w] for w in b if w in rk] for b in bk]
def lines(R,n=8000):
    out=[];S=[[b[i:i+75] for i in range(0,len(b),75)] for b in bk]; seq=[]
    [R.shuffle(b) for b in S]; seq=[x for a,b in zip(*S) for c in(a,b) for x in c]; extra=[x for c in S[0][len(S[1]):] for x in c]; seq=(seq+extra)[:]
    if len(seq)<n: raise SystemExit('short')
    i=k=0
    while k<n:
        m=R.choice((6,7,8,9,10)); l=[]
        while len(l)<m:
            l.append(seq[i]); i+=1
            if len(l)<m and R.random()<1/6: l.append(-1)      # filler
        out.append(l); k+=m
    return out
def band(seed,b=6):
    p=list(range(78)); R=random.Random(seed)
    for i in range(0,78,b): q=p[i:i+b]; R.shuffle(q); p[i:i+b]=q
    return p
COL=[list(range(78)),band(1),band(2),band(3)]
def enc(L,rule,R):
    if rule[0]=='down':      # blocks of so many lines, filled down the columns
        out=[]
        for i in range(0,len(L),rule[1]):
            b=L[i:i+rule[1]]; it=iter([x for l in b for x in l]); g=[[None]*len(l) for l in b]
            for j in range(max(map(len,b))):
                for l in g:
                    if j<len(l): l[j]=next(it)
            out+=g
        return out
    out=[]
    for l in L:
        o=[];tall=0
        for j,x in enumerate(l):
            if x<0: e=-1
            elif rule[0]=='none': e=x
            elif rule[0]=='columns': e=COL[j%rule[1]][x]
            elif rule[0]=='strip': e=(x+j%rule[1])%78
            elif rule[0]=='both': e=(COL[j%rule[1]][x]+tall*rule[2])%78
            elif rule[0]=='tallcol': e=COL[tall][x]
            elif rule[0]=='tallstrip': e=(x+tall*rule[1])%78
            o.append(e); tall=int(R.random()<.45)      # share of vords with a tall letter, about
        out.append(o)
    return out
def mi(L):
    J=collections.Counter((a,b) for l in L for a,b in zip(l,l[1:])); n=sum(J.values()); A=collections.Counter(); C=collections.Counter()
    for (a,b),k in J.items(): A[a]+=k; C[b]+=k
    return sum(k/n*math.log2(k*n/A[a]/C[b]) for (a,b),k in J.items())
def net(L,R,N=15): return mi(L)-np.mean([mi([R.sample(l,len(l)) for l in L]) for _ in range(N)])
for rule in [('none',),('columns',2),('columns',3),('columns',4),('strip',2),('strip',3),('strip',4),('strip',6),('tallcol',),('tallstrip',1),('tallstrip',3),('both',3,3),('both',4,4),('down',10),('down',25)]:
    v=[];c=[]
    for s in range(4):
        R=random.Random(960+s); E=enc(lines(R),rule,R); v.append(net(E,R)); q=collections.Counter(x for l in E for x in l if x>=0); z=sorted(q.values(),reverse=True); c.append((z[0]/sum(z),sum(z[:10])/sum(z)))
    print(f"{str(rule):18s} order {np.mean(v):+.3f} (SD {np.std(v,ddof=1):.3f}) | commonest ending {np.mean([a for a,_ in c]):.1%} ten commonest {np.mean([b for _,b in c]):.0%}")
