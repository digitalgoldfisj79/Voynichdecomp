import sys,os; sec=sys.argv[1]; os.environ['SECN']=sec; NEWLISTS=True; PF_ROW='any'; exec(open('/home/claude/fresh_20261223/scripts/t116_lib.py').read()); out={}
print(sec,'n',o['n'],'strips',[len(tables(h,o)[1]) for h in (0,1)],'missing blocks',[[(r,k) for r in('para','line','y','other') for k in 'aeoy' if (r,k) not in tables(h,o)[3]] for h in (0,1)],'first of row y',[tables(h,o)[2]['y'][0] for h in (0,1)],flush=True)
for row in ('any','other','y'):
    PF_ROW=row
    for sd in (0,5): r=run(row,dict(o,reps=6,seed=sd),False); out[row,sd]=r
    print(sec,'page fronts off',row,'J %.3f %.3f  card %.3f naive %.3f'%(out[row,0]['J'],out[row,5]['J'],(out[row,0]['score']+out[row,5]['score'])/2,(out[row,0]['naive']+out[row,5]['naive'])/2),flush=True)
pickle.dump(out,open(BASE+f'work/t116_pf_{sec}.pkl','wb'))
