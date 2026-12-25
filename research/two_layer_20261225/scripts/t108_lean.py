"""LOOKED AT, NOT A TEST: how hard does the text lean on its commonest endings? and what would perfect copying score on the endings measure?"""
src=open('/home/claude/fresh_20261223/scripts/t108_shape.py').read().split("if __name__")[0]; exec(src)
Y=pickle.load(open(BASE+'work/t105_counts.pkl','rb')); f=CUT['our endings']; rows=[['text','commonest','two','four','ten (share of what 78 lines cover)']]
def top(v,nm):
    t=[n for _,n in collections.Counter(v).most_common(78)]; s=sum(t); rows.append([nm]+[round(100*sum(t[:k])/s,1) for k in(1,2,4,10)]); print(f"{nm:46s}",rows[-1][1:])
for s in S: top([f(w) for ws in MS[s].values() for w in ws if f(w)],'manuscript '+s)
for a in('own','fitted'):
    for s in S: top([f(w) for ws in groups(FILES(a,s)[0],s).values() for w in ws if f(w)],f'build {a} {s}')
for k in('GART 1487 full','Breslau','Health 1443','Ortolf','Mainau c1400'):
    v=[(l,p) for l,p,_ in Y[k] if p not in('latin','number')]; top([l for l,p in v if p in('noun','verb','adj')],k+', content words'); top([l for l,p in v],k+', every word')
for s in S:
    v=[f(w) or '-' for ws in MS[s].values() for w in ws]; c=collections.Counter(v); print('floor',s,round(np.mean([js(collections.Counter(rng_.choice(v,len(v))),c) for _ in range(30)]),3)); 
    fo=[x for x in LAY[s]]
csv.writer(open(BASE+'T108_lean.csv','w')).writerows(rows)
