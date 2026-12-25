"""T119: the five figures, manuscript and plain German, for the nine sections and all together (T117 code)"""
src=open('/home/claude/fresh_20261223/scripts/t117_five.py').read(); head=src[src.index("os.environ['SECN']='stars'"):src.index("ms=five(")]; head=head[:head.index("D={s:")]+head[head.index("\nrg="):]
import sys,os,json,re; BASE_='/home/claude/fresh_20261223/'; exec(head); sys.path.insert(0,BASE_+'scripts'); import t119_sections as Q
T9=pickle.load(open(BASE_+'work/t116_counts.pkl','rb')); K=('entropy','zipf','near repeats','autocorrelation','line'); L,_=Q.lay(); P={s:[[[w for w in l if WOK.fullmatch(w)] for _,l in ls] for _,ls in L[s]] for s in Q.ORDER}
def german(n):
    r=[]
    for b in('GART 1487 full','Ortolf','Health 1443'):
        q=[re.sub('[^a-zäöüß]','',x.lower()) for _,_,x in T9[b]]; q=[x for x in q if x][:n]; ll=[q[i:i+9] for i in range(0,len(q),9)]; r.append(five([ll[i:i+15] for i in range(0,len(ll),15)]))
    return [float(np.mean([x[k] for x in r])) for k in K]
F={}
for name,ss in [(s,[s]) for s in Q.ORDER]+[('all',Q.ORDER)]: m=five([p for s in ss for p in P[s]]); F[name]=dict(ms=[float(m[k]) for k in K],de=german(m['vords']),n=int(m['vords'])); print(f"{name:9s}{m['vords']:6d}",' | '.join(f'{k} {a:.3f} de {b:.3f}' for k,a,b in zip(K,F[name]['ms'],F[name]['de'])))
json.dump(F,open('figures.json','w'))
