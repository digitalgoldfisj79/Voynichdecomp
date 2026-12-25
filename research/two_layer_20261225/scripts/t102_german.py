"""T102 phase 1: German known answers. args: dev|held  size  rules(0/1)"""
import io,contextlib; exec(open('/home/claude/fresh_20261223/scripts/t102_lib.py').read()); import importlib.util
s=importlib.util.spec_from_file_location('sl',B+'scripts/t95_slots.py'); SL=importlib.util.module_from_spec(s)
with contextlib.redirect_stdout(io.StringIO()): s.loader.exec_module(SL)
C=pickle.load(open(B+'work/t92_counts.pkl','rb')); SETS={'dev':['GART 1487 full','Breslau','Ulm wounds'],'held':['Herbal 1511','Ortolf','Admont','Pfalzpaint','Surgery 1497','Health 1443']}; TOP={'GART 1487 full':'h','Herbal 1511':'h','Ortolf':'r','Admont':'r','Breslau':'r','Ulm wounds':'w','Pfalzpaint':'w','Surgery 1497':'w','Health 1443':'k'}
which,SIZE,RULE,KT,DROP,REPS=sys.argv[1],*map(int,sys.argv[2:7]); rng=random.Random(102)
def seq(b,mp):
    L=[(l if mp is None else mp.get(l)) for l,p,_ in C[b] if p in('noun','verb','adj')]; return [x for x in L if x]
def layout(words,rank,n):
    """keep listed words, at most n, 8 to a line, 12 lines to a page; the scribe's rules if RULE"""
    s=[rank[w] for w in words if w in rank][:n]
    if RULE:
        o=[]; tall=False
        for x in s:
            o.append((x+1)%78 if tall and len(o)%8 else x); tall=rng.random()<.45
            if rng.random()<1/6: o.append(78); tall=rng.random()<.45
        s=o
    L=[s[i:i+8] for i in range(0,len(s),8)]; return [L[i:i+12] for i in range(0,len(L),12)]
def lean(X,Y):
    """what a reader of an unknown text can do: leave out the DROP commonest endings of the two sections together, keep the next KT, number them"""
    c=collections.Counter()
    for P in(X,Y): f=collections.Counter(s for p in P for l in p for s in l); n=sum(f.values()); c.update({s:v/n for s,v in f.items()})
    ix={s:i for i,(s,_) in enumerate(c.most_common(DROP+KT)[DROP:])}; return [[[[ix.get(s,-1) for s in l] for l in p] for p in P] for P in(X,Y)]
t78=lambda L:{w:i for i,(w,_) in enumerate(collections.Counter(L).most_common(78))}
OUT=[]
for nm,mp in(('single',None),('grouped',SL.MAPS['medium'])):
    for a,b in itertools.combinations(SETS[which],2):
        if TOP[a]==TOP[b]: continue
        A,Z=seq(a,mp),seq(b,mp); ca,cz=collections.Counter(A),collections.Counter(Z); po=collections.Counter({w:ca[w]/len(A)+cz[w]/len(Z) for w in set(ca)|set(cz)}); common={w:i for i,(w,_) in enumerate(po.most_common(78))}
        for kind in('next','near','page'):
            for how in('SAME','REUSE')*REPS:
                X=layout(A,common if how=='SAME' else t78(A),SIZE); Y=layout(Z,common if how=='SAME' else t78(Z),SIZE); n_=sum(len(l) for p in Y for l in p); X,Y=lean(X,Y); r=compare(X,Y,KT,kind,rng,60); OUT.append((nm,kind,how,a,b,n_,r))
for nm in('single','grouped'):
    for kind in('next','near','page'):
        g={}
        for h in('SAME','REUSE'):
            d=collections.defaultdict(list)
            for o in OUT:
                if o[:3]==(nm,kind,h): d[o[3:5]].append(o[6]['ratio'])
            g[h]=[np.mean(v) for v in d.values()],[x for v in d.values() for x in v]
        S_,U_=g['SAME'],g['REUSE']; auc=np.mean([[(a>b)+.5*(a==b) for a in S_[1]] for b in U_[1]]); print(f"{which} {SIZE} rules{RULE} top{KT} drop{DROP} {nm:8s}{kind:5s} SAME mean {np.mean(S_[1]):+.2f} SD {np.std(S_[1]):.2f} by pair {' '.join(f'{x:+.2f}' for x in S_[0])} | REUSE mean {np.mean(U_[1]):+.2f} SD {np.std(U_[1]):.2f} by pair {' '.join(f'{x:+.2f}' for x in U_[0])} | AUC {auc:.2f}")
pickle.dump(OUT,open(B+f'work/t102_german_{which}_{SIZE}_{RULE}_{KT}_{DROP}.pkl','wb'))
