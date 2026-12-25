"""T118: the five figures for each section on its own and all together: manuscript and plain German (three books cut to the same number of vords), by the T117 code"""
import json,re
src=open('/home/claude/fresh_20261223/scripts/t117_five.py').read(); head=src[src.index("os.environ['SECN']='stars'"):src.index("ms=five(")]
import sys,os; BASE_='/home/claude/fresh_20261223/'; exec(head)
T9=pickle.load(open(BASE_+'work/t116_counts.pkl','rb')); K=('entropy','zipf','near repeats','autocorrelation','line')
def german(n):
    r=[]
    for b in('GART 1487 full','Ortolf','Health 1443'):
        q=[re.sub('[^a-zäöüß]','',x.lower()) for _,_,x in T9[b]]; q=[x for x in q if x][:n]; ll=[q[i:i+9] for i in range(0,len(q),9)]; r.append(five([ll[i:i+15] for i in range(0,len(ll),15)]))
    return [float(np.mean([x[k] for x in r])) for k in K]
F={}
for name,ss in [(s,[s]) for s in S]+[('all',S)]:
    m=five([p for s in ss for p in D[s]['ms']]); o=[five([p for s in ss for p in D[s]['ours'][k]]) for k in range(5)]; F[name]=dict(ms=[float(m[k]) for k in K],de=german(m['vords']),py=[float(np.mean([x[k] for x in o])) for k in K],sd=[float(np.std([x[k] for x in o],ddof=1)) for k in K],n=int(m['vords'])); print(name,m['vords'],*(f"{k}: {a:.3f} {b:.3f} de {c:.3f} |" for k,a,b,c in zip(K,F[name]['ms'],F[name]['py'],F[name]['de'])))
json.dump(F,open('figures.json','w'))
