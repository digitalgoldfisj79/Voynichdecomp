import csv, collections, numpy as np
B='/home/claude/fresh_20261223/'; G=B+'ext_naibbe/repo/figure_utils/gaskell_bowern_2022/'; rd=lambda p:{r['text']:r for r in csv.DictReader(open(p,encoding='utf-8',errors='replace'))}
enc=rd(G+'results/metrics_enciphered.csv'); K=[k for k in next(iter(enc.values())) if k!='text']; v=lambda r:np.array([float(r[k]) for k in K]); sd=np.array([v(r) for r in enc.values()]).std(0,ddof=1)
g=collections.defaultdict(list)
for p in ('t88_42/r0','t88_42/r1','t89_42/r0'): [g[t.split(' - ')[0]].append(v(r)/sd) for t,r in rd(B+f'work/{p}/metrics.csv').items()]
w=csv.writer(open(B+'T89_results_table.csv','w')); w.writerow(['manuscript version','arm a, no s','SD','arm c, with s','SD','gain','combined SD','ratio'])
for m in ('manuscriptA','ms_asis','ms_join_known','ms_join_all'):
    D={a:[float(np.linalg.norm(x-g[m][0])) for x in g[a]] for a in 'abcd'}; A,C=D['a'],D['c']; s=np.hypot(np.std(A,ddof=1),np.std(C,ddof=1)); d=np.mean(A)-np.mean(C); w.writerow([m]+[round(float(z),3) for z in (np.mean(A),np.std(A,ddof=1),np.mean(C),np.std(C,ddof=1),d,s,d/s)])
    print(m,{a:(round(np.mean(x),2),round(np.std(x,ddof=1),2)) for a,x in D.items()},f'gain {d:.2f} combined SD {s:.2f} ratio {abs(d)/s:.1f}')
    if m!='manuscriptA':
        q=(np.mean(g['a'],0)-g[m][0])**2-(np.mean(g['c'],0)-g[m][0])**2; print('   gain sits in:',[(K[i],round(float(q[i]),2)) for i in np.argsort(-q)[:4]],'total',round(float(q.sum()),2))
