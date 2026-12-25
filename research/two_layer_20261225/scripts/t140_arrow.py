"""T140: slope and arrow of an order. A book = list of sheets; a sheet = list of (slot, page) ; page = list of (first line of paragraph?, [vords]).
usage: dev | held | real"""
import sys,json,re,pickle,collections,itertools,numpy as np
sys.path.insert(0,'/home/claude/fresh_20261223/scripts'); from t139_ends import allsheets,OK
B='/home/claude/fresh_20261223/'; W=B+'work/t140/'
# ---------- the manuscript's layout ----------
import csv
LAY=[r['folio'] for r in csv.DictReader(open(B+'review_v1/pack1/texts/layout.tsv'),delimiter='\t')]; POS={f:i for i,f in enumerate(dict.fromkeys(LAY))}
def block(key,test=lambda q:True):
    d=allsheets()[key]; pages={}
    for s,ls in d.items():
        if test(s):
            for f,st,l in ls: pages.setdefault((POS[f],s),[]).append((st,[w for w in l if OK.fullmatch(w)]))
    return pages            # (place in the book, sheet) -> lines
# ---------- the two figures ----------
def index(pages):
    ks=sorted(pages); T={}; seq=[np.array([T.setdefault(w,len(T)) for _,l in pages[k] for w in l],int) for k in ks]; V=list(T); by=collections.defaultdict(list)
    for i,w in enumerate(V):
        for j in range(len(w)+1): by[w[:j]+'*'+w[j:],'i'].append(i)
        for j in range(len(w)): by[w[:j]+'*'+w[j+1:],'s'].append(i); 
    e=set()
    for (k,t),v in by.items():
        if t=='s':
            for a,b in itertools.combinations(v,2): e.add((min(a,b),max(a,b)))
    for i,w in enumerate(V):
        for j in range(len(w)):
            x=T.get(w[:j]+w[j+1:])
            if x is not None and x!=i: e.add((min(i,x),max(i,x)))
    E=np.array(sorted(e)) if e else np.zeros((0,2),int); return ks,seq,len(V),E
def first(seq,order,n):
    f=np.full(n,10**9); t=0
    for i in order: s=seq[i]; u,k=np.unique(s,return_index=True); f[u]=np.minimum(f[u],t+k); t+=len(s)
    return f,t
def share(f,E,n):
    m=np.full(n,10**9); np.minimum.at(m,E[:,0],f[E[:,1]]); np.minimum.at(m,E[:,1],f[E[:,0]]); return float((m<f).mean())
def arrow(seq,order,n,E):
    a=share(first(seq,order,n)[0],E,n); b=share(first([s[::-1] for s in seq],order[::-1],n)[0],E,n); return a-b
def slope(D,pos,same):
    p=np.abs(pos[:,None]-pos[None]); i=np.triu_indices(len(pos),1); k=~same[i]; return float(np.corrcoef(D[i][k],p[i][k])[0,1])
def orders(ks,R,rng):
    """deal sheets to one another's places: the pages of a sheet go, in their own order, to the pages' places of the sheet whose place it takes"""
    sh=sorted({k[1] for k in ks},key=lambda s:min(k[0] for k in ks if k[1]==s)); own={s:[i for i,k in enumerate(ks) if k[1]==s] for s in sh}; n=len(sh); import math
    P=list(itertools.permutations(range(n)))[1:] if math.factorial(n)<=720 else [rng.permutation(n) for _ in range(R)]
    pl=np.array([k[0] for k in ks],float)
    for p in P:
        pos=np.zeros(len(ks))
        for a,b in enumerate(p):
            x,y=own[sh[a]],own[sh[b]]; q=pl[y]; pos[x]=np.interp(np.linspace(0,1,len(x)) if len(x)>1 else [.5],np.linspace(0,1,len(y)) if len(y)>1 else [0],q)+np.arange(len(x))*1e-6
        yield pos
def between(pages,R=2000,seed=0):
    rng=np.random.default_rng(seed); ks,seq,n,E=index(pages); C=np.zeros((len(ks),n)); 
    for i,s in enumerate(seq): np.add.at(C[i],s,1)
    H=np.sqrt(C/np.maximum(C.sum(1,keepdims=True),1)); D=np.sqrt(np.maximum(0,1-H@H.T)); same=np.array([[a[1]==b[1] for b in ks] for a in ks]); pos=np.array([k[0] for k in ks],float)
    o=[slope(D,pos,same),arrow(seq,list(np.argsort(pos)),n,E)]; N=np.array([[slope(D,p,same),arrow(seq,list(np.argsort(p)),n,E)] for p in orders(ks,R,rng)]); m,s=N.mean(0),N.std(0,ddof=1); return dict(obs=o,mean=m.tolist(),sd=s.tolist(),z=((np.array(o)-m)/s).tolist(),best=[float((N[:,j]>=o[j]).mean()) for j in(0,1)],n=len(N))
def inside(pages,R=200,seed=0):
    rng=np.random.default_rng([seed,1]); o=0; N=np.zeros(R); w=0
    for k,ls in pages.items():
        L=[l for st,l in ls if not st and l]
        if len(L)<4: continue
        ks,seq,n,E=index({(i,'x'):[(0,l)] for i,l in enumerate(L)}); r=list(range(len(L))); o+=n*arrow(seq,r,n,E); w+=n
        for j in range(R): N[j]+=n*arrow(seq,list(rng.permutation(len(L))),n,E)
    o/=w; N/=w; return dict(obs=o,mean=float(N.mean()),sd=float(N.std(ddof=1)),z=float((o-N.mean())/N.std(ddof=1)))
# ---------- a plain copy-and-change writer (not Timm's code) ----------
SW=[('k','t','p','f'),('C','S'),('o','a'),('r','l','s','d'),('A','B','D')]; UN=[('cth','T'),('ckh','K'),('cph','P'),('cfh','F'),('sh','S'),('ch','C'),('iiin','D'),('iin','A'),('in','B'),('ee','E')]
def enc(w):
    for a,b in UN: w=w.replace(a,b)
    return w
def dec(w):
    for a,b in reversed(UN): w=w.replace(b,a)
    return w
def change(w,rng):
    w=list(enc(w)); r=rng.random()
    if r<.55:
        c=[(i,g) for i,x in enumerate(w) for g in SW if x in g]
        if c: i,g=c[rng.integers(len(c))]; w[i]=g[rng.integers(len(g))]
    elif r<.8:
        p='oqdCy'[rng.integers(5)]; w=(w[1:] if len(w)>2 and w[0] in 'oqdy' and rng.random()<.5 else ([p]+w if w[0]!=p else w))
    elif len(w)>2: del w[rng.integers(len(w))]
    return dec(''.join(w))
def writer(layout,share_copied,rng,stock,local=.8):
    """each vord: with the given share, copy one from the ten lines before (local) or anywhere before, and change it 6 times in 10; else draw from a fixed stock"""
    out={}; past=[]; seed=['daiin','chol','ol','chor','chedy','okaiin','sho','qokeey']
    for k in sorted(layout):
        pg=[]
        for st,l in layout[k]:
            L=[]
            for _ in l:
                if rng.random()<share_copied:
                    src=seed if not past else (past[rng.integers(max(0,len(past)-10),len(past))] if rng.random()<local else past[rng.integers(len(past))]); w=src[rng.integers(len(src))] if len(src) else seed[rng.integers(8)]
                    if rng.random()<.6: w=change(w,rng)
                    if not 1<=len(w)<=10: w=seed[rng.integers(8)]
                else: w=stock[rng.integers(len(stock))]
                L.append(w)
            pg.append((st,L)); past.append(L) if L else None
        out[k]=pg
    return out
def shuffled(pages,rng):
    ks=sorted(pages); pos=next(orders(ks,1,rng)); return {(float(p),k[1]):pages[k] for p,k in zip(pos,ks)}
# ---------- known answers ----------
def german(k):
    if k=='gart':
        import re as _r; P=json.load(open(B+'ext_gart1487/pages.json')); return [w for p in P for w in _r.findall('[a-z]+',p['expanded'].lower())]
    import t86_vocab as G; return [n for _,n in G.words(k) if n]
def fill(layout,words,start):
    o={}; i=start
    for k in sorted(layout):
        pg=[]
        for st,l in layout[k]: pg.append((st,words[i:i+len(l)])); i+=len(l)
        o[k]=pg
    return o
def job(a):
    kind,seed,stage=a; rng=np.random.default_rng([140,{'dev':0,'held':1}[stage],seed,len(kind)]); lay=LAYOUT
    if kind in GER: w=GER[kind]; pg=fill(lay,w,int(rng.integers(max(1,len(w)-7300))))
    else:
        c,sh=kind.split('/'); pg=writer(lay,int(c)/100,rng,STOCK)
        if sh=='shuffled': pg=shuffled(pg,rng)
    b=between(pg,300,seed); i=inside(pg,60,seed) if not kind.endswith('shuffled') else dict(z=np.nan,obs=np.nan); return kind,b['z'][0],b['z'][1],i['z'],b['obs'][0],b['obs'][1],i['obs']
if __name__=='__main__':
    from multiprocessing import Pool
    st=sys.argv[1]; HA=block(('H','A','1'),lambda s:s[0] in 'ABCDEFG'); BA=block(('B','B','2')); SA=block(('S','B','3'))
    if st in('dev','held'):
        LAYOUT=HA; STOCK=[w for p in SA.values() for _,l in p for w in l]; GER={'gart':german('gart')} if st=='dev' else {'ortolf':german('ortolf'),'breslau':german('breslau')}; n=6 if st=='dev' else 10
        K=['100/true','50/true','25/true','0/true','100/shuffled','50/shuffled']+list(GER)
        with Pool(2) as p: R=p.map(job,[(k,s,st) for k in K for s in range(n)],chunksize=1)
        pickle.dump(R,open(W+st+'.pkl','wb')); print('text            slope: ratio (middle, lowest, highest), seen | arrow between sheets | arrow inside the page')
        for k in K:
            q=np.array([r[1:] for r in R if r[0]==k],float); print(f'{k:14s}',' | '.join('%5.1f (%5.1f %5.1f) %d/%d'%(np.median(q[:,j]),q[:,j].min(),q[:,j].max(),(q[:,j]>=2).sum(),len(q)) if not np.isnan(q[:,j]).all() else '-' for j in(0,1,2)),'| figures %.3f %.3f %.3f'%tuple(np.median(q[:,3:],0)))
