exec(open('/home/claude/fresh_20261223/scripts/t104_split.py').read().split("H,T=sec(")[0])
LV=collections.defaultdict(list); [LV[n].append(v) for n,v in Q]; LV={n:[x for v in vs for x in v] for n,vs in LV.items()}; lv=sorted(LV); SHL=list(SH.values())
def tri(shl,j,cut=None):
    C=[collections.Counter((x[j] or '-') for n in s for x in LV[n]) for s in shl]; D=np.zeros((5,5))
    for a,b in itertools.combinations(range(5),2):
        n,m=sum(C[a].values()),sum(C[b].values()); d=0
        for k in set(C[a])|set(C[b]): p,q=C[a][k]/n,C[b][k]/m; r=(p+q)/2; d+=(p*np.log2(p/r) if p else 0)/2+(q*np.log2(q/r) if q else 0)/2
        D[a,b]=D[b,a]=d
    return D
PT=[]
for s in range(5):
    r=[x for x in range(5) if x!=s]
    for k in(1,2,3): a=(r[0],r[k]); b=tuple(x for x in r[1:] if x!=r[k]); PT.append((a,b,s))
def score(D,p):
    w=[D[p[0]],D[p[1]]]; al=[D[a,b] for a,b in itertools.combinations(range(5),2)]; return (sum(al)-sum(w))/8-np.mean(w)
nm=list(SH); g=random.Random(7)
for j,t in((1,'endings'),(0,'fronts')):
    D=tri(SHL,j); z=sorted(((score(D,p),p) for p in PT),reverse=True); print(t,'best three of 15:',[(round(s,3),[nm[x] for x in p[0]],[nm[x] for x in p[1]],nm[p[2]]) for s,p in z[:3]]); N=[]; NS=[]
    for _ in range(2000):
        q=lv[:]; g.shuffle(q); E=tri([tuple(q[i:i+2]) for i in range(0,10,2)],j); N.append(max(score(E,p) for p in PT))
    print('   best score',round(z[0][0],4),'| leaves shuffled, best of 15: mean',round(np.mean(N),4),'SD',round(np.std(N,ddof=1),4),'ratio',round((z[0][0]-np.mean(N))/np.std(N,ddof=1),2),'| as good or better',np.mean(np.array(N)>=z[0][0]))
    ld=lambda a,b: tri([(a,),(b,),(a,),(a,),(a,)],j)[0,1]; P={(a,b):ld(a,b) for a,b in itertools.combinations(lv,2)}; same=np.mean([P[s] for s in SHL]); print('   two leaves of one sheet',round(same,3),'| any two leaves',round(np.mean(list(P.values())),3))
