"""T135: 42-measure distances from the manuscript's same sides. python3 t135_dist.py RUNDIR [reference arm ...]"""
import csv,glob,collections,sys,numpy as np
B='/home/claude/fresh_20261223/'; rd=lambda p:list(csv.DictReader(open(p,encoding='utf-8',errors='replace'))); R=rd(B+'review_v1/pack1/measure_42/metrics_enciphered.csv'); K=[k for k in R[0] if k!='text']; v=lambda r:np.array([float(r[k]) for k in K]); sd=np.array([v(r) for r in R]).std(0,ddof=1); V=collections.defaultdict(list)
for p in glob.glob(sys.argv[1]+'/r?/metrics.csv'):
    for r in rd(p): V[r['text'].split(' - ')[0]].append(v(r)/sd)
T=np.mean(V['ms'],0); D={a:np.array([np.linalg.norm(x-T) for x in X]) for a,X in V.items()}; refs=sys.argv[2:]
for a in sorted(D,key=lambda a:D[a].mean()):
    line=f'{a:18s} n {len(D[a]):2d}  {D[a].mean():.2f} ({D[a].std(ddof=1):.2f})'
    for r in refs:
        c=np.hypot(D[a].std(ddof=1),D[r].std(ddof=1)); line+=f'  | from {r} {D[a].mean()-D[r].mean():+.2f}, SD {c:.2f}, ratio {(D[a].mean()-D[r].mean())/c:+.1f}'
    print(line)
