"""T95: 42-measure distance of every scenario on each section, against the manuscript (T90 runs averaged)."""
import csv,collections,pickle,glob,sys,numpy as np
B='/home/claude/fresh_20261223/'; G=B+'ext_naibbe/repo/figure_utils/gaskell_bowern_2022/'; rd=lambda p:{r['text']:r for r in csv.DictReader(open(p,encoding='utf-8',errors='replace'))}
enc=rd(G+'results/metrics_enciphered.csv'); K=[k for k in next(iter(enc.values())) if k!='text']; v=lambda r:np.array([float(r[k]) for k in K]); sd=np.array([v(r) for r in enc.values()]).std(0,ddof=1); g=collections.defaultdict(list)
for p in glob.glob(B+'work/t90_42/r?/metrics.csv')+glob.glob(B+'work/t94_42/r?/metrics.csv')+glob.glob(B+'work/t95_42/*/r?/metrics.csv'):
    for x,r in rd(p).items(): g[x.split(' - ')[0]].append(v(r)/sd)
M={k[10:]:np.mean(l,0) for k,l in g.items() if k.startswith('manuscript')}; D=collections.defaultdict(dict); VEC=g
for k,l in g.items():
    if k.startswith('manu'): continue
    if '@' in k: s,t=k.split('@')
    elif '_' in k and k.split('_')[0] in M: s,t=k.split('_',1); t='T90 '+t
    else: continue
    D[t][s]=[float(np.linalg.norm(x-M[s])) for x in l]
def pk(s,t): return pickle.load(open(B+f'work/t95_pk/{s}@{t}.pkl','rb'))
if __name__=='__main__':
    S=sys.argv[1].split(','); f=sys.argv[2] if len(sys.argv)>2 else ''; R=[]
    for t,d in D.items():
        if all(s in d for s in S) and (f in t or t.startswith('T90')): m=np.mean([np.mean(d[s]) for s in S]); e=np.sqrt(sum(np.var(d[s],ddof=1) for s in S))/len(S); R.append((m,e,t,d))
    for m,e,t,d in sorted(R,key=lambda x:x[0]):
        c='' if t.startswith('T90') else f"cells {max(z['cells'] for s in S for z in pk(s,t))} read {min(z['read back'] for s in S for z in pk(s,t)):.0%}"; print(f"{t:38s} mean {m:.2f} (SD {e:.2f}) | "+' '.join(f"{s} {np.mean(d[s]):.2f} ({np.std(d[s],ddof=1):.2f})" for s in S)+f" | {c}")
