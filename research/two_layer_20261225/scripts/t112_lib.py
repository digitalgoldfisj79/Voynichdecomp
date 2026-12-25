"""T112: one generator, one scorecard. usage: import with SECN set"""
import os,io,contextlib,sys,math,glob,pickle,random as _r
BASE='/home/claude/fresh_20261223/'
with contextlib.redirect_stdout(io.StringIO()): exec(open(BASE+'scripts/t90_a74.py').read().split("os.makedirs(BASE + 'work/t74_txt'")[0])
import numpy as np, collections, re
SEC5={'herbalA':('H','A','P'),'pharma':('P','A','P'),'herbalB':('H','B','P'),'stars':('S','B','P'),'bathing':('B','B','P'),'sky':('AZC',None,'CRP')}
WOK=re.compile(r'[a-wyz]+'); G={}; SP={}
def gl(w):
    if w not in G: G[w]=glyphs(w)
    return G[w]
def sp(w):
    if w not in SP: a,b=split(w); SP[w]=(a if b else w, b or '-')
    return SP[w]
FOL=lambda f:re.match(r'f\d+',f).group(0)
# ---------- scorecard
def cnt(x): return collections.Counter(x)
def shares(c,keys): n=sum(c.values()); return np.array([c[k]/n for k in keys])
def Hc(c): v=np.array(list(c.values()),float); v/=v.sum(); return -(v*np.log2(v)).sum()
def MI(a,b,R=4,g=np.random.default_rng(1)):
    _,a=np.unique(a,return_inverse=True); _,b=np.unique(b,return_inverse=True); m=b.max()+1; k=(a.max()+1)*m; n=len(a)
    def H(z): c=np.bincount(z); c=c[c>0]/n; return -(c*np.log2(c)).sum()
    h=lambda b:-H(a*m+b); return h(b)-np.mean([h(g.permutation(b)) for _ in range(R)])
def JS(c1,c2):
    n,m=sum(c1.values()),sum(c2.values()); d=0
    for k in c1.keys()|c2.keys(): p,q=c1[k]/n,c2[k]/m; r=(p+q)/2; d+=(p*math.log2(p/r) if p else 0)/2+(q*math.log2(q/r) if q else 0)/2
    return d
def jsx(x,y,g=np.random.default_rng(2),R=4):
    """distance less what two draws of the pooled text give"""
    c1,c2=cnt(x),cnt(y); z=np.array(list(x)+list(y),dtype=object); f=[]
    for _ in range(R): g.shuffle(z); f.append(JS(cnt(z[:len(x)]),cnt(z[len(x):])))
    return max(JS(c1,c2)-np.mean(f),0)
def srt(x,n): c=np.array(sorted(cnt(x).values(),reverse=True),float); c/=c.sum(); return np.pad(c,(0,max(0,n-len(c))))[:n]
def tvs(x,y,n=1500): return .5*np.abs(srt(x,n)-srt(y,n)).sum()
def bunchv(pg,lo,hi):
    n=np.array([len(p) for p in pg],float); C=[cnt(p) for p in pg]; T=cnt([x for p in pg for x in p]); N=n.sum(); a=b=0
    for k,_ in T.most_common(hi)[lo:hi]: o=np.array([c[k] for c in C],float); p=T[k]/N; e=n*p; a+=((o-e)**2-e*(1-p)*(1-n/N)).sum(); b+=(e**2).sum()
    return a/b if b else 0
def crossv(pg,PR,hi=10):
    n=np.array([len(p) for p in pg],float); C=[cnt(p) for p in pg]; T=cnt([x for p in pg for x in p]); N=n.sum(); a=b=0
    for k,_ in T.most_common(hi):
        p=T[k]/N; x=np.array([c[k] for c in C],float)-n*p
        for i,j in PR: a+=x[i]*x[j]; b+=n[i]*p*n[j]*p
    return a/b if b else 0
DISTS=['endings used','lean of endings','fronts used','lean of fronts','lean of whole vords','vord lengths','lengths of different vords']
def raw(names,PG,paras):
    """PG = folio sides -> lines -> vords. everything the card needs that does not compare with the manuscript"""
    L=[[[w for w in l if WOK.fullmatch(w)] for l in pg] for pg in PG]; fl=[[w for l in pg for w in l] for pg in L]; ws=[w for p in fl for w in p]; E=[sp(w)[1] for w in ws]; F=[sp(w)[0] for w in ws]; n=len(ws); M=min(n,2000); g=np.random.default_rng(5); d={}
    keep=[i for i,p in enumerate(fl) if len(p)>=20]; fe=[[sp(w)[1] for w in fl[i]] for i in keep]; ff=[[sp(w)[0] for w in fl[i]] for i in keep]; fv=[fl[i] for i in keep]; nm=[FOL(names[i]) for i in keep]; PR=[(i,j) for i in range(len(nm)) for j in range(i+1,len(nm)) if nm[i]==nm[j]]
    d['_E'],d['_F'],d['_W']=E,F,ws; d['_LT']=[len(gl(w)) for w in ws]; d['_LY']=[len(gl(w)) for w in set(ws)]
    ix=[g.choice(n,M,False) for _ in range(6)]; wa=np.array(ws,dtype=object); cs=[cnt(wa[i]) for i in ix]
    d['different vords']=np.mean([len(c)/M for c in cs]); d['one-offs']=np.mean([sum(v==1 for v in c.values())/len(c) for c in cs])
    q=g.choice(n,M,False); d['tie front-ending']=MI(np.array(F)[q],np.array(E)[q])
    d['bunch, common endings']=bunchv(fe,0,10); d['bunch, rare endings']=bunchv(fe,10,78); d['bunch, common fronts']=bunchv(ff,0,10); d['bunch, common vords']=bunchv(fv,0,20); d['front and back alike']=crossv(fe,PR)
    inn=[[w for w in l[1:-1]] for pg in L for l in pg if len(l)>=4]; full=lambda w:sp(w)[1]!='-' and len(gl(w))>=3 and w!='daiin'; pa=[(sp(a)[1],sp(b)[1]) for l in inn for a,b in zip(l,l[1:]) if full(a) and full(b)]; r=[]; tot=lambda P:MI(np.array([a for a,_ in P]),np.array([b for _,b in P]),2)
    sh=[]
    for l in inn: l=list(l); g.shuffle(l); sh+=[(sp(a)[1],sp(b)[1]) for a,b in zip(l,l[1:]) if full(a) and full(b)]
    d['link, neighbouring endings']=tot(pa)-tot(sh)
    jn=[(gl(a)[-1],gl(b)[0]) for pg in L for l in pg for a,b in zip(l,l[1:])]; d['last glyph to next first']=MI(np.array([a for a,_ in jn]),np.array([b for _,b in jn]))
    pl=[('f' if j==0 else 'l' if j==len(l)-1 else 'i',gl(w)[0],gl(w)[-1]) for pg in L for l in pg if len(l)>2 for j,w in enumerate(l)]; d['place, first glyph']=MI(np.array([a for a,*_ in pl]),np.array([b for _,b,_ in pl])); d['place, last glyph']=MI(np.array([a for a,*_ in pl]),np.array([b for *_,b in pl]))
    fi=[gl(l[0])[0][0] in 'ptkf' for pg,ps in zip(PG,paras) for p,l in zip(ps,pg) if p and l and WOK.fullmatch(l[0])]; d['paragraph opens tall']=np.mean(fi) if fi else 0
    d['same vord twice running']=np.mean([a==b for pg in L for l in pg for a,b in zip(l,l[1:])])
    def above(key):
        a=b=0; ca=cb=0
        for pg in L:
            K=[[key(w) for w in l] for l in pg]
            for i in range(1,len(K)):
                if not K[i] or not K[i-1]: continue
                c=cnt(K[i-1]); a+=sum(c[x] for x in K[i]); ca+=len(K[i])*len(K[i-1])
                for j in range(len(K)):
                    if abs(j-i)>=3 and K[j]: c=cnt(K[j]); b+=sum(c[x] for x in K[i]); cb+=len(K[i])*len(K[j])
        return a/ca-(b/cb if cb else 0)
    d['same vord, line above']=above(lambda w:w); d['same ending, line above']=above(lambda w:sp(w)[1]); d['letter given the one before']=H2(ws)
    return d
SCAL=['different vords','one-offs','tie front-ending','bunch, common endings','bunch, rare endings','bunch, common fronts','bunch, common vords','front and back alike','link, neighbouring endings','last glyph to next first','place, first glyph','place, last glyph','paragraph opens tall','same vord twice running','same vord, line above','same ending, line above','letter given the one before']
def dists(a,b):
    h=lambda x,y:.5*sum(abs(cnt(x)[k]/len(x)-cnt(y)[k]/len(y)) for k in range(1,16)); return {'endings used':jsx(a['_E'],b['_E']),'lean of endings':tvs(a['_E'],b['_E']),'fronts used':jsx(a['_F'],b['_F']),'lean of fronts':tvs(a['_F'],b['_F']),'lean of whole vords':tvs(a['_W'],b['_W']),'vord lengths':h(a['_LT'],b['_LT']),'lengths of different vords':h(a['_LY'],b['_LY'])}
class Card:
    def __init__(s,sec,R=24):
        L=_lay(SEC5[sec]); s.sec=sec; s.L=L; s.names=[f for f,_ in L]; s.paras=[[p for p,_ in ls] for _,ls in L]; s.PG=[[l for _,l in ls] for _,ls in L]; s.m=raw(s.names,s.PG,s.paras); g=_r.Random(12); fo=sorted({FOL(f) for f in s.names}); D=collections.defaultdict(list); X=collections.defaultdict(list)
        for _ in range(R):
            q=fo[:]; g.shuffle(q); A=set(q[::2]); ia=[i for i,f in enumerate(s.names) if FOL(f) in A]; ib=[i for i in range(len(L)) if i not in ia]; ra,rb=(raw([s.names[i] for i in ii],[s.PG[i] for i in ii],[s.paras[i] for i in ii]) for ii in (ia,ib))
            for k in SCAL: D[k].append(ra[k]-rb[k])
            for k,v in dists(ra,rb).items(): X[k].append(v)
        s.u={k:max(float(np.std(D[k]))/math.sqrt(2),1e-4) for k in SCAL}; s.u.update({k:max(float(np.mean(v))/(2 if 'used' in k else math.sqrt(2)),1e-3) for k,v in X.items()})
    def z(s,PG):
        r=raw(s.names,PG,s.paras); d=dists(r,s.m); return {**{k:d[k]/s.u[k] for k in DISTS},**{k:(r[k]-s.m[k])/s.u[k] for k in SCAL}},{**d,**{k:r[k] for k in SCAL}}
def total(z,cap=10): return float(np.mean([min(abs(v),cap) for v in z.values()]))
def card(sec):
    p=BASE+f'work/t112_card_{sec}.pkl'
    if not os.path.exists(p): c=Card(sec); pickle.dump(c.__dict__,open(p,'wb'))
    c=Card.__new__(Card); c.__dict__=pickle.load(open(p,'rb')); return c
