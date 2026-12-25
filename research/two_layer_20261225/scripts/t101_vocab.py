"""T101: how far apart are word lists of the same and of different topics, as single words and as grouped properties, against the endings of the sections? 78 commonest lines, JS distance in bits."""
import pickle,collections,itertools,csv,numpy as np,io,contextlib,random
src=open('/home/claude/fresh_20261223/scripts/t101_shape.py').read().split('A=[')[0]; exec(src)
import importlib.util; s=importlib.util.spec_from_file_location('sl',BASE+'scripts/t95_slots.py'); SL=importlib.util.module_from_spec(s)
with contextlib.redirect_stdout(io.StringIO()): s.loader.exec_module(SL)
C=pickle.load(open(BASE+'work/t92_counts.pkl','rb')); T={'herbal':('GART 1487 full','Herbal 1511'),'recipes':('Ortolf','Admont','Breslau'),'health':('Health 1443',),'wounds':('Ulm wounds','Pfalzpaint','Surgery 1497')}; top={b:t for t,bs in T.items() for b in bs}
rng=random.Random(1); R=[['kind','a','b','same topic','shared of 78','distance']]
t78=lambda c:collections.Counter(dict(c.most_common(78)))
for nm,mp in(('single words',None),('grouped properties',SL.MAPS['medium'])):
    q={}
    for b in top:
        L=[(l if mp is None else mp.get(l)) for l,p,_ in C[b] if p in('noun','verb','adj')]; L=[x for x in L if x]; i=rng.randrange(max(1,len(L)-4000)); q[b]=t78(collections.Counter(L[i:i+4000]))      # 4,000 running words, about a section's size
        q[b+'*']=t78(collections.Counter(L[(i+4000)%max(1,len(L)-4000):][:4000]))
    D=collections.defaultdict(list)
    for a,b in itertools.combinations(top,2): d=js(q[a],q[b]); D[top[a]==top[b]].append(d); R.append([nm,a,b,top[a]==top[b],len(set(q[a])&set(q[b])),round(d,3)])
    print(nm,'same topic',[round(x,2) for x in D[True]],'median',round(np.median(D[True]),3),'| different topic median',round(np.median(D[False]),3),'range',round(min(D[False]),3),round(max(D[False]),3))
S=['herbalB','stars','bathing']; M={s:P(BASE+f'work/t101_txt/manuscript{s} - 00.txt')[0] for s in S}
for a,b in itertools.combinations(S,2): d=js(t78(M[a]),t78(M[b])); R.append(['endings',a,b,'',len(set(t78(M[a]))&set(t78(M[b]))),round(d,3)]); print('endings',a,b,round(d,3))
csv.writer(open(BASE+'T101_vocabulary_distances.csv','w')).writerows(R)
