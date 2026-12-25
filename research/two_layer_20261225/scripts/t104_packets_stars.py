exec(open('/home/claude/fresh_20261223/scripts/t104_split_stars.py').read().split("H,T=sec(")[0])
LV=collections.defaultdict(list); [LV[n].append(v) for n,v in Q]; LV={n:[x for v in vs for x in v] for n,vs in LV.items()}; lv=sorted(LV); SHL=list(SH.values())
def tri(shl,j,cut=None):
    C=[collections.Counter((x[j] or '-') for n in s for x in LV[n]) for s in shl]; D=np.zeros((6,6))
    for a,b in itertools.combinations(range(len(C)),2):
        n,m=sum(C[a].values()),sum(C[b].values()); d=0
        for k in set(C[a])|set(C[b]): p,q=C[a][k]/n,C[b][k]/m; r=(p+q)/2; d+=(p*np.log2(p/r) if p else 0)/2+(q*np.log2(q/r) if q else 0)/2
        D[a,b]=D[b,a]=d
    return D
PT=[((0,k),*x) for k in range(1,6) for r in [[y for y in range(1,6) if y!=k]] for x in (((r[0],r[1]),(r[2],r[3])),((r[0],r[2]),(r[1],r[3])),((r[0],r[3]),(r[1],r[2])))]
def score(D,p): w=[D[a] for a in p]; al=[D[a,b] for a,b in itertools.combinations(range(6),2)]; return (sum(al)-sum(w))/12-np.mean(w)
nm=list(SH); g=random.Random(7)
for j,t in((1,'endings'),(0,'fronts')):
    D=tri(SHL,j); z=sorted(((score(D,p),p) for p in PT),reverse=True); print(t,'best three of 15:',[(round(s,3),[[nm[x] for x in y] for y in p]) for s,p in z[:3]]); N=[]; NS=[]
    for _ in range(2000):
        q=lv[:]; g.shuffle(q); E=tri([tuple(q[i:i+2]) for i in range(0,12,2)],j); N.append(max(score(E,p) for p in PT))
    print('   best score',round(z[0][0],4),'| leaves shuffled, best of 15: mean',round(np.mean(N),4),'SD',round(np.std(N,ddof=1),4),'ratio',round((z[0][0]-np.mean(N))/np.std(N,ddof=1),2),'| as good or better',np.mean(np.array(N)>=z[0][0]))
    ld=lambda a,b: tri([(a,),(b,),(a,),(a,),(a,),(a,)],j)[0,1]; P={(a,b):ld(a,b) for a,b in itertools.combinations(lv,2)}; same=np.mean([P[s] for s in SHL]); print('   two leaves of one sheet',round(same,3),'| any two leaves',round(np.mean(list(P.values())),3))
