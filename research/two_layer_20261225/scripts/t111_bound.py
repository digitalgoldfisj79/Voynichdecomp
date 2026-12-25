"""bound: is the bunching of the commons a slow drift (front and back of a folio alike) or does it change side by side, as topics do? And how strong is it against German?"""
src=open('/home/claude/fresh_20261223/scripts/t111_v2.py').read().split("\nif __name__")[0]; exec(src); BASE_='/home/claude/fresh_20261223/'
fn=lambda w:split(w)[1] or '-'
def pairs(names):
    F=collections.defaultdict(list); [F[re.match(r'f\d+',f).group(0)].append(i) for i,f in enumerate(names)]; return [tuple(v[:2]) for v in F.values() if len(v)>=2]
def shared(pg,PR,lo=10,hi=78):
    """part of the bunching that front and back of one folio have in common (cross product, free of counting noise), over the whole of it"""
    n=np.array([len(p) for p in pg],float); C=[collections.Counter(p) for p in pg]; T=collections.Counter(); [T.update(c) for c in C]; N_=n.sum(); r=[k for k,_ in T.most_common(hi)]; o=[]
    for band in(r[:lo],r[lo:hi]):
        a=b=0
        for k in band:
            p=T[k]/N_; x=np.array([c[k] for c in C],float)-n*p
            for i,j in PR: a+=x[i]*x[j]; b+=n[i]*p*n[j]*p
        o.append(a/b)
    t=bunch(pg,lo,hi); return o,t
D={}
fresh=[r[2] for r in sc if str(r[4]).startswith('15,2')]; fresh=[k for k in fresh if len(S[k])>2500 and k not in OK and k!='F205']; oldb=[k for k in OK if len(S[k])>2500]
G=collections.defaultdict(list)
for k in fresh+oldb:
    c=kinds2(S[k])
    for s,P in PAGES.items():
        for u in('content words','every word'):
            p=pages(c[u],L2[s])
            if p: q,t=shared(p,pairs([f for f,_ in P])); G[u,s].append((t[0],q[0]/t[0] if t[0]>.005 else np.nan,t[1],q[1]/t[1] if t[1]>.005 else np.nan))
print('strength of bunching, and share of it that front and back of a folio have in common')
for s,P in PAGES.items():
    q,t=shared([[fn(w) for w in v] for _,v in P],pairs([f for f,_ in P])); g=np.array(G['content words',s]); e=np.array(G['every word',s]); h=lambda a:f"{np.nanmedian(a):.2f} ({np.nanquantile(a,.05):.2f}-{np.nanquantile(a,.95):.2f})"
    print(f"{s:9s} folios {len(pairs([f for f,_ in P])):3d} | COMMONS strength {t[0]:.3f}, German content {h(g[:,0])}, every word {h(e[:,0])} | shared by both sides {q[0]/t[0]:.0%}, German content {h(g[:,1])} || REST strength {t[1]:.2f}, German content {h(g[:,2])} | shared {q[1]/t[1]:.0%}, German {h(g[:,3])}")
# order along the section: commons rates of neighbouring folios against far ones
print('likeness of the ten-common mix, by distance in folios (cross product over expected)')
for s,P in PAGES.items():
    pg=[[fn(w) for w in v] for _,v in P]; n=np.array([len(p) for p in pg],float); C=[collections.Counter(p) for p in pg]; T=collections.Counter(); [T.update(c) for c in C]; N_=n.sum(); top=[k for k,_ in T.most_common(10)]; fo=[int(re.match(r'f(\d+)',f).group(1)) for f,_ in P]; X=np.array([[c[k]-m*T[k]/N_ for k in top] for c,m in zip(C,n)]); E=np.array([[m*T[k]/N_ for k in top] for m in n]); o=collections.defaultdict(lambda:[0,0])
    for i in range(len(P)):
        for j in range(i+1,len(P)): d=abs(fo[i]-fo[j]); b='same' if d==0 else '1' if d==1 else '2-4' if d<5 else '5+'; o[b][0]+=(X[i]*X[j]).sum(); o[b][1]+=(E[i]*E[j]).sum()
    print('  ',s,{b:round(o[b][0]/o[b][1],3) for b in('same','1','2-4','5+') if o[b][1]})
