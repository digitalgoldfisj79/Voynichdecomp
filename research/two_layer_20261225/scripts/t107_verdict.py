exec(open('/home/claude/fresh_20261223/scripts/t104_split.py').read().split("H,T=sec(")[0])
sys.path.insert(0,BASE+'scripts'); import t95_table as T_; D=collections.defaultdict(list); s0=open('/home/claude/fresh_20261223/scripts/t102_t96check.py').read()
for p in glob.glob(BASE+'work/t107_42/*/r?/metrics.csv'):
    for x,r in T_.rd(p).items(): s,t=x.split(' - ')[0].split('@') if '@' in x else (0,0); D[t].append(float(np.linalg.norm(T_.v(r)/T_.sd-T_.M[s]))) if t else 0
GR={75:0,84:0,78:0,81:0,76:1,83:1,77:1,82:1,79:2,80:2}
def gaps(W):
    q=parts(W,ALLP); X=[[x for n,v in q if GR[n]==g_ for x in v] for g_ in range(3)]; return np.array([dist(X[a],X[b],1,1500,40)[0] for a,b in((0,1),(0,2),(1,2))])
m=np.mean([gaps(MSB) for _ in range(5)],0); print('manuscript gaps',m.round(4)); rows=[['version','42 measures','SD','pools-tubes','pools-79/80','tubes-79/80','miss from manuscript gaps','SD of miss']]; rows.append(['manuscript','','',*m.round(4),'',''])
old={t:'work/t105_txt/bathing@across_any1_'+t+' - *.txt' for t in('lists1','lists2')}
for t in sorted(D)+list(old):
    G_=np.array([gaps(text(p)) for p in sorted(glob.glob(BASE+(old.get(t) or f'work/t107_txt/bathing@{t} - *.txt')))]); e=np.sqrt(((G_-m)**2).mean(1)); a=D.get(t) or [np.nan]*2; rows.append([t,round(np.mean(a),2),round(np.std(a,ddof=1),2),*G_.mean(0).round(4),round(e.mean(),4),round(e.std(ddof=1),4)]); print(rows[-1],'n',len(a),len(G_))
csv.writer(open(BASE+'T107_results_table.csv','w')).writerows(rows)
