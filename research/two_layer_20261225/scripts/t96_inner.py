"""T96 stage 3: where is the order? Known answers first, then the manuscript. arg: section"""
import os,sys,glob,pickle; os.environ['SECN']=sys.argv[1]; SEC_=sys.argv[1]
import io,contextlib
with contextlib.redirect_stdout(io.StringIO()): exec(open('/home/claude/fresh_20261223/scripts/t90_a74.py').read().split("os.makedirs(BASE + 'work/t74_txt'")[0])
R_=random.Random(9696); SHAPE=[[(para,len(l)) for para,l in ls] for _,ls in ALLP]
def en(w): return ('daiin' if w=='daiin' else split(w)[1] or w) if re.fullmatch('[a-wyz]+',w) else '?'
def pages(W): return [[(para,[(en(w),int(bool(re.search('[ktpf]',w)))) for w in l]) for (para,_),l in zip(ls,pg)] for (_,ls),pg in zip(ALLP,W)]
def pairs(P):
    """every way of pairing endings: dict name -> list of (class, a, b)"""
    D=collections.defaultdict(list)
    for pg in P:
        blocks=[]
        for para,l in pg:
            for j in range(1,len(l)-2):
                a,b=l[j][0],l[j+1][0]; D['next'].append((0,a,b)); D['by tall letter'].append((l[j][1],a,b))
                for K in range(2,7): D[f'turns of {K}'].append((j%K,a,b))
            if para or not blocks: blocks.append([])
            blocks[-1].append(l)
        for bl in blocks:
            for x,y in zip(bl,bl[1:]): D['below'] += [(0,x[j][0],y[j][0]) for j in range(1,min(len(x),len(y))-1)]
            s=[(l[j][0],0<j<len(l)-1) for l in bl for j in range(len(l))]
            for k in range(2,9): D[f'lag {k}'] += [(0,a[0],b[0]) for a,b in zip(s,s[k:]) if a[1] and b[1]]
            t=[(l[j][0],0<j<len(l)-1) for j in range(max(map(len,bl))) for l in bl if j<len(l)]; D['down the paragraph'] += [(0,a[0],b[0]) for a,b in zip(t,t[1:]) if a[1] and b[1]]
        t=[l for _,l in pg]; s=[(l[j][0],0<j<len(l)-1) for j in range(max(map(len,t))) for l in t if j<len(l)]; D['down the page'] += [(0,a[0],b[0]) for a,b in zip(s,s[1:]) if a[1] and b[1]]
    return D
def mi_(L):
    J=collections.Counter(L); n=len(L); A=collections.Counter(); C=collections.Counter(); K=collections.Counter()
    for (k,a,b),v in J.items(): A[(k,a)]+=v; C[(k,b)]+=v; K[k]+=v
    return sum(v/n*math.log2(v*K[k]/A[(k,a)]/C[(k,b)]) for (k,a,b),v in J.items())
def sh1(l):
    m=[x[0] for x in l[1:-1]]; R_.shuffle(m); return [l[0]]+[(e,x[1]) for e,x in zip(m,l[1:-1])]+[l[-1]] if len(l)>2 else l
def shuf(P): return [[(para,sh1(l)) for para,l in pg] for pg in P]      # inner endings move among inner places; edges, tall letters and places stay
def look(P,N=40):
    O={k:mi_(v) for k,v in pairs(P).items()}; T=collections.defaultdict(list)
    for _ in range(N):
        for k,v in pairs(shuf(P)).items(): T[k].append(mi_(v))
    return {k:(O[k]-np.mean(T[k]),np.std(T[k],ddof=1)) for k in O}
def text(p):
    ls=[l.split() for l in open(p)]; it=iter(ls); return [[next(it) for _ in pg] for pg in SHAPE]
KEYS=['next','below','down the paragraph','down the page','by tall letter']+[f'turns of {K}' for K in range(2,7)]+[f'lag {k}' for k in range(2,9)]; OUT={}
for r in('across','downpar','downpage','strip3','tall1','both','Naibbe'):
    Z=[look(pages(text(p)),20) for p in sorted(glob.glob(BASE+(f'work/t96_txt/{SEC_}@{r}_medium78_f1 - 0*.txt' if r!='Naibbe' else f'work/t90_txt/{SEC_}_refit - 0*.txt')))[:3]]; OUT[r]={k:(np.mean([z[k][0] for z in Z]),np.std([z[k][0] for z in Z],ddof=1),np.mean([z[k][1] for z in Z])) for k in KEYS}; print(f"{SEC_:8s} {r:9s}",' '.join(f"{k.replace('down the ','down-').replace('turns of ','K').replace('by tall letter','tall').replace('lag ','L')}:{OUT[r][k][0]:+.3f}" for k in KEYS),flush=True)
OUT['manuscript']=look(pages(MSB),200); print(f"{SEC_:8s} MANUSCR. ",' '.join(f"{k.replace('down the ','down-').replace('turns of ','K').replace('by tall letter','tall').replace('lag ','L')}:{OUT['manuscript'][k][0]:+.3f}({OUT['manuscript'][k][0]/OUT['manuscript'][k][1]:+.1f})" for k in KEYS)); pickle.dump(OUT,open(BASE+f'work/t96_inner_{SEC_}.pkl','wb'))
