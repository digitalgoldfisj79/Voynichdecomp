exec(open('/home/claude/fresh_20261223/scripts/t104_split.py').read().split("H,T=sec(")[0])
sys.path.insert(0,BASE+'scripts'); import t95_table as T_; D=collections.defaultdict(list)
for p in glob.glob(BASE+'work/t105_42/*/r?/metrics.csv'):
    for x,r in T_.rd(p).items(): s,t=x.split(' - ')[0].split('@'); D[t].append(float(np.linalg.norm(T_.v(r)/T_.sd-T_.M[s])))
def gap(W):
    q=parts(W,ALLP); a=[x for n,v in q if n in(75,84,78,81) for x in v]; b=[x for n,v in q if n not in(75,84,78,81) for x in v]; return dist(a,b,1,1500,40)[0]
rows=[['version','42 measures','SD','pool sheets against the rest, endings']]; print('manuscript gap',round(gap(MSB),3))
for t,v in sorted(D.items()): g_=[gap(text(p)) for p in sorted(glob.glob(BASE+f'work/t105_txt/bathing@{t} - *.txt'))]; rows.append([t,round(np.mean(v),2),round(np.std(v,ddof=1),2),round(np.mean(g_),4)]); print(t,round(np.mean(v),2),'SD',round(np.std(v,ddof=1),2),'n',len(v),'| gap',round(np.mean(g_),4),'SD',round(np.std(g_,ddof=1),4))
csv.writer(open(BASE+'T105_results_table.csv','w')).writerows(rows)
