"""T89: the manuscript scored ten times and averaged, so one lucky run cannot set the yardstick; also re-checks T88's other arms."""
import csv, collections, numpy as np
B='/home/claude/fresh_20261223/'; G=B+'ext_naibbe/repo/figure_utils/gaskell_bowern_2022/'; rd=lambda p:{r['text']:r for r in csv.DictReader(open(p,encoding='utf-8',errors='replace'))}
enc=rd(G+'results/metrics_enciphered.csv'); K=[k for k in next(iter(enc.values())) if k!='text']; v=lambda r:np.array([float(r[k]) for k in K]); sd=np.array([v(r) for r in enc.values()]).std(0,ddof=1)
def load(ps,pre=''):
    g=collections.defaultdict(list)
    for p in ps: [g[pre+t.split(' - ')[0]].append(v(r)/sd) for t,r in rd(B+f'work/{p}/metrics.csv').items()]
    return g
g=load(('t88_42/r0','t88_42/r1')); g.update(load(('t87_42/r0','t87_42/r1'))); ms=load(('t89r/r0','t89r/r1')); w=csv.writer(open(B+'T89_results_table.csv','w')); w.writerow(['manuscript version','build','42 measures','SD','gain over no s','combined SD','ratio'])
x=np.array(ms['ms_asis']); print('manuscript, same text ten times: distance of one run from the mean',round(float(np.mean(np.linalg.norm(x-x.mean(0),axis=1))),2),'noisy measures',[(K[i],round(float(x.std(0,ddof=1)[i]),2)) for i in np.argsort(-x.std(0))[:4]])
for m in ms:
    M=np.mean(ms[m],0); D={a:[float(np.linalg.norm(z-M)) for z in g[a]] for a in ('a','b','c','d','latin_full_leaf','latin_cut_leaf','gart_take','h1511_take')}; A=D['a']
    for a in D:
        C=D[a]; s=np.hypot(np.std(A,ddof=1),np.std(C,ddof=1)); d=np.mean(A)-np.mean(C); print(m,a,f'{np.mean(C):.2f} ({np.std(C,ddof=1):.2f}) gain over a {d:+.2f} SD {s:.2f} ratio {abs(d)/s:.1f}'); w.writerow([m,a]+[round(float(z),3) for z in (np.mean(C),np.std(C,ddof=1),d,s,d/s)])
