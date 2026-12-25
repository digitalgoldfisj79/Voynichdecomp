import pickle,glob,sys,numpy as np,collections
D=sys.argv[1]; pat=sys.argv[2]; B='/home/claude/fresh_20261223/work/'
R={}
for s in('bathing','herbalA'):
    for p in glob.glob(B+f'{D}/{s}@{pat}.pkl'): r=pickle.load(open(p,'rb')); R.setdefault(r['tag'],{})[s]=r
R={t:x for t,x in R.items() if len(x)==2}; J=lambda x:(x['bathing']['score']+x['herbalA']['score'])/2; ok={t:x for t,x in R.items() if max(x[s]['cells'] for s in x)<=414}
print(len(R),'scored,',len(ok),'inside 414 cells'); T=sorted(ok,key=lambda t:J(ok[t]))
base=dict(ok[T[0]]['bathing']['o'])
for t in T[:12]: x=ok[t]; o=x['bathing']['o']; print(t,round(J(x),2),'q13',round(x['bathing']['score'],2),'hA',round(x['herbalA']['score'],2),'in2',x['bathing']['within'],x['herbalA']['within'],'notes',f"{x['bathing']['note']:.0%}/{x['herbalA']['note']:.0%}",'cells',x['bathing']['cells'],{k:o[k] for k in o if k in('v','k','m','n','fav','nf','rw','ra','rf','jf','jb','rows','cols','th','fth','jth','lastf','jrow','wh','words')})
for s in('bathing','herbalA'): t=T[0]; z=ok[t][s]['z']; print(s,t,[(k,round(v,1)) for k,v in sorted(z.items(),key=lambda x:-abs(x[1]))[:12]])
# marginal effect of each dial
for k in('v','k','m','n','fav','nf','rw','ra','rf','jf','jb','rows','cols','th','fth','jth','lastf','jrow','wh','words'):
    g=collections.defaultdict(list); [g[x['bathing']['o'][k]].append((x['bathing']['score'],x['herbalA']['score'])) for x in ok.values()]
    if len(g)>1: print(k,' '.join(f"{a}:{np.mean([q[0] for q in v]):.2f}/{np.mean([q[1] for q in v]):.2f}" for a,v in sorted(g.items(),key=lambda x:str(x[0]))))
