"""T116 Q3: J before and after the word-list repairs, same seeds. python3 t116_rescore.py SEC"""
import sys,os; sec=sys.argv[1]; os.environ['SECN']=sec
src=open('/home/claude/fresh_20261223/scripts/t115_gen12.py').read().split("\nif __name__")[0].replace("ARGV=list(sys.argv)","ARGV=['x','%s','x']"%sec); exec(src)
D_=[l for l in open(BASE+'work/t115_final_dials.txt') if l.startswith('nocontact ')][0].split()[1:]; o=parse(D_+['reps=6']); out={}
r=run('old',o,False); print(sec,'old lists J %.3f card %.3f naive %.3f'%(r['J'],r['score'],r['naive']),flush=True); out['old']=r
N_=pickle.load(open(BASE+'work/t116_counts.pkl','rb')); T9.update({b:q for b,q in N_.items()})
o2=dict(o,n=min(len(tables(0,o)[1]),len(tables(1,o)[1]))); r=run('new',o2,False); print(sec,'new lists n',o2['n'],'J %.3f card %.3f naive %.3f'%(r['J'],r['score'],r['naive']),flush=True); out['new']=r
o3=dict(o,seed=5); T9.update(pickle.load(open(BASE+'work/t105_counts.pkl','rb'))); r=run('oldseed',o3,False); print(sec,'old lists, other dice J %.3f'%r['J'],flush=True); out['otherdice']=r
pickle.dump(out,open(BASE+f'work/t116_rescore_{sec}.pkl','wb'))
