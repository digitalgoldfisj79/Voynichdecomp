import pickle,random,collections,itertools,numpy as np,sys
B='/home/claude/fresh_20261223/'
def phi(pages,idx,kind,wt=None):
    """pages: list of pages, each a list of lines of symbols (ints, -1 = not used). returns phi matrix over the K symbols"""
    K=idx; N=np.zeros((K,K))
    if kind=='page':
        for pg in pages:
            c=np.bincount([s for l in pg for s in l if 0<=s<K],minlength=K).astype(float); t=c.sum()
            if t>1: N+=(np.outer(c,c)-np.diag(c))/(t-1)
    else:
        for pg in pages:
            for l in pg:
                for d in ((1,) if kind=='next' else (1,2,3)):
                    for a,b in zip(l,l[d:]):
                        if 0<=a<K and 0<=b<K:
                            N[a,b]+=1
                            if kind=='near': N[b,a]+=1
    np.fill_diagonal(N,0) if False else None
    n=N.sum(); r=N.sum(1); c=N.sum(0); E=np.outer(r,c)/max(n,1); ok=E>0; F=np.zeros_like(N); F[ok]=(N[ok]-E[ok])/np.sqrt(E[ok]*n); np.fill_diagonal(F,0); return F
def within(pages,K,kind,rng,R=16):
    o=[]
    for _ in range(R):
        p=pages[:]; rng.shuffle(p); h=len(p)//2; o.append((phi(p[:h],K,kind)*phi(p[h:],K,kind)).sum())
    return float(np.mean(o))
def compare(X,Y,K,kind,rng,perm=200,block=6):
    """ratio, z of the raw cross product against swapping names among endings of like frequency in Y, reliabilities"""
    FX,FY=phi(X,K,kind),phi(Y,K,kind); T=(FX*FY).sum(); wx,wy=within(X,K,kind,rng),within(Y,K,kind,rng)
    f=np.bincount([s for pg in Y for l in pg for s in l if 0<=s<K],minlength=K); od=list(np.argsort(-f)); P=[]
    for _ in range(perm):
        q=od[:]; off=rng.randrange(block)
        cuts=[0]+list(range(off or block,K,block))+[K]
        for a,b in zip(cuts,cuts[1:]): s=q[a:b]; rng.shuffle(s); q[a:b]=s
        m=np.empty(K,int); m[od]=q; P.append((FX*FY[np.ix_(m,m)]).sum())
    d=np.sqrt(max(wx,1e-9)*max(wy,1e-9)); return dict(ratio=(T-np.mean(P))/d,raw=T/d,z=(T-np.mean(P))/np.std(P,ddof=1),sd=np.std(P,ddof=1)/d,wx=wx,wy=wy)
def shapes(od):
    """for 40 endings: class pairs (last glyph of the one, last glyph of the other) and (last glyph of the one, first glyph of the other)"""
    L={g:i for i,g in enumerate(sorted({e[-1] for e in od}))}; A={g:i for i,g in enumerate(sorted({e[0] for e in od}))}; l=np.array([L[e[-1]] for e in od]); f=np.array([A[e[0]] for e in od]); k=len(od); return (l[:,None]*99+l[None,:]).ravel(),(l[:,None]*99+f[None,:]).ravel()
def phi_shape(pages,K,G,it=25):
    """as phi for next-door neighbours, but chance now also carries every habit that goes by shape: fitted to rows, columns and both class tables"""
    N=np.zeros((K,K))
    for pg in pages:
        for l in pg:
            for a,b in zip(l,l[1:]):
                if 0<=a<K and 0<=b<K: N[a,b]+=1
    np.fill_diagonal(N,0); n=N.sum(); E=np.ones((K,K)); np.fill_diagonal(E,0); ix=[np.unique(g,return_inverse=True)[1].ravel() for g in G]; tg=[np.bincount(i,N.ravel()) for i in ix]
    for _ in range(it):
        for ax in(1,0): s=E.sum(ax,keepdims=True); t=N.sum(ax,keepdims=True); E=E*np.divide(t,s,out=np.zeros_like(s),where=s>0)
        for i,t in zip(ix,tg): s=np.bincount(i,E.ravel()); E=E*(np.divide(t,s,out=np.zeros_like(s),where=s>0)[i]).reshape(K,K)
    r,c=N.sum(1),N.sum(0); D=np.outer(r,c); F=np.zeros_like(N); ok=(D>0)&(E>1e-6); F[ok]=(N[ok]-E[ok])/np.sqrt(D[ok]); np.fill_diagonal(F,0); return F
def compare2(X,Y,K,f,rng,perm=200,block=6,R=16):
    """as compare, for any phi function f"""
    FX,FY=f(X),f(Y); T=(FX*FY).sum()
    def wi(P):
        o=[]
        for _ in range(R): p=P[:]; rng.shuffle(p); h=len(p)//2; o.append((f(p[:h])*f(p[h:])).sum())
        return float(np.mean(o))
    wx,wy=wi(X),wi(Y); fr=np.bincount([s for pg in Y for l in pg for s in l if 0<=s<K],minlength=K); od=list(np.argsort(-fr)); P=[]
    for _ in range(perm):
        q=od[:]; off=rng.randrange(block); cuts=[0]+list(range(off or block,K,block))+[K]
        for a,b in zip(cuts,cuts[1:]): s=q[a:b]; rng.shuffle(s); q[a:b]=s
        m=np.empty(K,int); m[od]=q; P.append((FX*FY[np.ix_(m,m)]).sum())
    d=np.sqrt(max(wx,1e-9)*max(wy,1e-9)); return dict(ratio=(T-np.mean(P))/d,sd=np.std(P,ddof=1)/d,z=(T-np.mean(P))/np.std(P,ddof=1),wx=wx,wy=wy)
