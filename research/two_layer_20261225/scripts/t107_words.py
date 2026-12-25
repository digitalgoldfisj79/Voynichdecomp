"""T107 test 1: do the three subjects lie apart as the three groups of sheets do?"""
exec(open('/home/claude/fresh_20261223/scripts/t104_split.py').read().split("H,T=sec(")[0])
P=[('75/84','78/81'),('76/83','77/82'),('79/80',)]; X=[[x for k in g_ for x in S[k]] for g_ in P]; pr=[(0,1),(0,2),(1,2)]
M=[dist(X[a],X[b],1,1500,200) for a,b in pr]; print('manuscript endings: pools-tubes, pools-79/80, tubes-79/80',[(round(d,4),round(s,4)) for d,s in M]); MF=[dist(X[a],X[b],0,1500,100) for a,b in pr]; print('fronts',[round(d,4) for d,_ in MF])
Y=pickle.load(open(BASE+'work/t105_counts.pkl','rb')); w=pickle.load(open(BASE+'work/t107_women.pkl','rb')); CN_=('noun','verb','adj')
BK={'b':{k:[l for l,p,_ in Y[k] if p in CN_] for k in('bath Health 1443','bath Breslau','bath Ortolf')},'w':{'Bruges':w},'l':{k:[l for l,_,_ in Y[k]] for k in Y if k.startswith('water')}}
def pick(s,n):      # each book weighs the same
    v=list(BK[s].values()); return [(0,x) for b in v for x in g.choices(b,k=n//len(v))]
def D(a,b,n=1200,R=60):
    r=[]
    for _ in range(R):
        u,v=pick(a,n),pick(b,n); z=[x for _,x in u+v]; g.shuffle(z); r.append(js([x for _,x in u],[x for _,x in v])-js(z[:len(z)//2],z[len(z)//2:]))
    return np.mean(r),np.std(r,ddof=1)
G={frozenset(p):D(*p) for p in('bw','bl','wl')}; print('words: baths-women, baths-water, women-water',[(round(d,3),round(s,3)) for d,s in G.values()])
def bd(u,v,n=400,R=60):
    r=[]
    for _ in range(R): x,y=g.choices(u,k=n),g.choices(v,k=n); z=x+y; g.shuffle(z); r.append(js(x,y)-js(z[:n],z[n:]))
    return np.mean(r)
print('same subject, two books:'); 
for s in 'bl':
    for a,b in itertools.combinations(BK[s],2): print('  ',a,'/',b,round(bd(BK[s][a],BK[s][b]),2))
print('different subject, two books:',{a+b:sorted(round(bd(u,v),2) for u in BK[a].values() for v in BK[b].values()) for a,b in('bw','bl','wl')})
m=np.array([d for d,_ in M]); res=[]
for pm in itertools.permutations('bwl'): x=np.array([G[frozenset((pm[a],pm[b]))][0] for a,b in pr]); k=(x@m)/(x@x); res.append((float(np.sqrt(np.mean((k*x-m)**2))),''.join(pm),round(k,3)))
res.sort(); print('six deals (pools, tubes, 79/80), best first:',[(p,round(e,4),k) for e,p,k in res])
# leave out one book at a time
books=[(s,k) for s in 'bl' for k in BK[s]]
for s,k in books:
    sv=BK[s].pop(k); G2={frozenset(p):D(*p,R=30)[0] for p in('bw','bl','wl')}; r=[]
    for pm in itertools.permutations('bwl'): x=np.array([G2[frozenset((pm[a],pm[b]))] for a,b in pr]); q=(x@m)/(x@x); r.append((float(np.sqrt(np.mean((q*x-m)**2))),''.join(pm)))
    print('without',k,[round(v,3) for v in G2.values()],'best',min(r)[1]); BK[s][k]=sv
pickle.dump((M,{''.join(sorted(k)):v for k,v in G.items()},res),open(BASE+'work/t107_words.pkl','wb'))
