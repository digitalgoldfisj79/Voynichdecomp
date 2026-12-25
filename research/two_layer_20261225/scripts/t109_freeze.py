exec(open('/home/claude/fresh_20261223/scripts/t109_phase1.py').read().split("F0={u")[0])
FAM={'words (content, as spelled) and syllables':['content words','word as spelled','syllable'],'every word, small ones as one':['every word'],'word endings':['last two','ending from last vowel'],'last three letters, letter pairs':['last three','letter pairs'],'letters and pairs mixed':['letters and pairs mixed'],'recipe properties, word openings':['first two','recipe properties, medium','recipe properties, coarse'],'last letter':['last letter'],'letters':['letters']}
FO={u:f for f,us in FAM.items() for u in us}; RF={u:ref([u],DEV) for u in FO}
def verdict(c):
    d={u:tv(c,RF[u]) for u in RF}; u=min(d,key=d.get); return FO[u],u,d[u],d
def run(books,nm):
    J=collections.defaultdict(collections.Counter); Z=collections.defaultdict(list)
    for (u,k),cs in C.items():
        if k in books: f,_,_,d=verdict(cs[0]); J[FO[u]][f]+=1; Z[FO[u]].append(min(d[x] for x in FAM[FO[u]]))
    n=sum(sum(c.values()) for c in J.values()); ok=sum(J[f][f] for f in J); print(f'{nm}: right {ok}/{n} = {ok/n:.1%}'); 
    for f in FAM: t=sum(J[f].values()); print(f'   {f:44s} {J[f][f]}/{t} = {J[f][f]/t:.0%}', {a:b for a,b in J[f].items() if a!=f})
    return J,Z
if __name__=='__main__':
    ALL={k for _,k in C}; run(DEV,'development'); J,Z=run(ALL-DEV,'HELD OUT'); LIM={f:float(np.quantile(z,.95)) for f,z in Z.items()}; print('19-in-20 limit per family (held-out books to the family):',{f[:22]:round(v,3) for f,v in LIM.items()}); pickle.dump((FAM,RF,LIM),open(B+'work/t109_frozen.pkl','wb'))
