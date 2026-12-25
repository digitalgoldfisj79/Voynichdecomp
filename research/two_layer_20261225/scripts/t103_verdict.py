import sys,glob,csv,pickle,collections,numpy as np
B='/home/claude/fresh_20261223/'; sys.path.insert(0,B+'scripts'); import t95_table as T
D=collections.defaultdict(dict)
for p in glob.glob(B+'work/t103_42/*/r?/metrics.csv'):
    for x,r in T.rd(p).items(): s,t=x.split(' - ')[0].split('@'); D[t].setdefault(s,[]).append(float(np.linalg.norm(T.v(r)/T.sd-T.M[s])))
S=['herbalA','pharma','herbalB','stars']; N={s:min(np.mean(T.D[q][s]) for q in('T90 his','T90 refit')) for s in S}; R=[['version','section','42 measures','SD','gap to old rule','ratio','nearer Naibbe','neighbour link, whole vords','manuscript link','gap in SD']]
for a in('tall1_any0','across_any0','across_any1'):
    o=[]
    for s in S:
        z,q=D[a][s],D['tall1_any0'][s]; d=np.mean(z)-np.mean(q); c=np.hypot(np.std(z,ddof=1),np.std(q,ddof=1)); L=pickle.load(open(B+f'work/t103_link_{s}.pkl','rb')); R.append([a,s]+[round(float(x),3) for x in(np.mean(z),np.std(z,ddof=1),d,d/c,N[s],L[a][0],L['ms'][0],L[a][2])]); o.append(f"{s} {np.mean(z):.2f} ({np.std(z,ddof=1):.2f}) {d/c:+.1f} n{len(z)}")
    print(f"{a:12s} mean {np.mean([np.mean(D[a][s]) for s in S]):.2f} | "+' | '.join(o))
print('nearer Naibbe',{k:round(float(v),2) for k,v in N.items()},round(np.mean(list(N.values())),2)); csv.writer(open(B+'T103_results_table.csv','w')).writerows(R)
