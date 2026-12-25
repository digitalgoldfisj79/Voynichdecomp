"""T132: the manuscript is one text, so its own figures on the shuffled checks carry shuffle noise. Same definitions, many shuffles, and the held count again."""
import sys; sys.argv=['x','/home/claude/fresh_20261223/review_v1/pack1']; sys.path.insert(0,'/home/claude/fresh_20261223/scripts')
import t132_recount as T, csv, statistics as st
from multiprocessing import Pool
P=sys.argv[1]
if __name__=='__main__':
    with Pool(2) as p: M=p.starmap(T.count,[(P+'/texts/manuscript.txt',1000+i) for i in range(60)])
    a=list(csv.DictReader(open('/home/claude/fresh_20261223/work/t132_recount.csv'))); S=['build','naibbe_published','naibbe_A_recipe','naibbe_refitted','dealt_by_place']; m=[st.mean(x) for x in zip(*M)]; sd=[st.stdev(x) for x in zip(*M)]
    for k in range(25):
        if sd[k]>0: print(k+1,f'manuscript one run SD {sd[k]:.4f}, mean of 60 runs {m[k]:.4f}','| ratio to manuscript',{s:round((float(a[k][s])-(1 if k+1 in T.ONE else 0))/(m[k]-(1 if k+1 in T.ONE else 0)),2) for s in S} if k+1 not in(7,8,11) else '')
    print('held of 25 with the manuscript at its mean:',{s:sum(T.held(k+1,float(a[k][s]),m[k]) for k in range(25)) for s in S})
    c={s:[sum(T.held(k+1,float(a[k][s]),o[k]) for k in range(25)) for o in M] for s in S}; print('held, run by run of the manuscript (lowest, mean, highest):',{s:(min(v),round(st.mean(v),1),max(v)) for s,v in c.items()})
