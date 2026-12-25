"""T136 phase 1: the instrument on known answers. python3 t136_phase1.py BOOK   (GART 1487 full to make it, Breslau to try it unseen). The manuscript is not read."""
import sys,pickle,random,re,json,numpy as np; sys.path.insert(0,'/home/claude/fresh_20261223/scripts'); import t136_fair as F
from multiprocessing import Pool
BOOK=sys.argv[1]; G=pickle.load(open(F.B+'work/t116_counts.pkl','rb')); W=[re.sub('[^a-zäöüßâêîôûſ]','',r.lower()) for _,_,r in G[BOOK]]; W=[w for w in W if w]; SH=[[int(r['vords']) for r in F.LAY if 0]]; NL=[]; 
for r in F.LAY:
    if r['line']=='1': NL.append([])
    NL[-1].append(int(r['vords']))
N=sum(map(sum,NL))
def pour(w):
    it=iter(w); return [[[next(it) for _ in range(n)] for n in s] for s in NL]
book=pour(W[:N]); rest=W[N:]; assert len(rest)>=N,(BOOK,len(rest),N); ref=F.Ref(book)
def chain3(seed):
    c={}
    for w in rest:
        t='^^'+w+'$'
        for i in range(2,len(t)): c.setdefault(t[i-2:i],[]).append(t[i])
    R=random.Random(seed); o=[]
    while len(o)<N:
        h='^^'; w=''
        while len(w)<16:
            x=R.choice(c[h])
            if x=='$': break
            w+=x; h=h[1]+x
        if w: o.append(w)
    return pour(o)
def real(i): s=(len(rest)-N)*i//9; return pour(rest[s:s+N])
def dealt(seed): R=random.Random(seed); return pour([R.choice(rest) for _ in range(N)])
def mix(i,d):
    a,b=real(i),chain3(900+i); R=random.Random(77+i); k=set(R.sample(range(len(a)),round(d*len(a)))); return [b[j] if j in k else a[j] for j in range(len(a))]
def job(x): k,i=x; t={'real':lambda:real(i),'made':lambda:chain3(i),'made2':lambda:chain3(100+i),'dealt':lambda:dealt(i),'mix25':lambda:mix(i,.25),'mix50':lambda:mix(i,.5),'mix75':lambda:mix(i,.75)}[k](); return F.measure(t,ref,None,i)
if __name__=='__main__':
    K=['real','made','made2','dealt','mix25','mix50','mix75']
    with Pool(2) as p: r=p.map(job,[(k,i) for k in K for i in range(10)],chunksize=1)
    V={k:np.array(r[10*j:10*j+10]) for j,k in enumerate(K)}; m=np.array(F.measure(book,ref)); s=F.unit(book,ref); json.dump(dict(m=m.tolist(),s=s.tolist(),V={k:v.tolist() for k,v in V.items()}),open(F.B+f'work/t136_{BOOK.split()[0]}.json','w'))
    print(BOOK); print('measure'.ljust(18),'book     unit   |',' '.join(k.rjust(15) for k in K))
    for j,nm in enumerate(F.NAMES): print(nm.ljust(18),f'{m[j]:7.3f} {s[j]:7.4f} |',' '.join(f'{V[k][:,j].mean():7.3f}({V[k][:,j].std(ddof=1):.3f})'.rjust(15) for k in K))
    for a,b in (('real','made'),('mix25','made'),('mix50','made'),('mix75','made'),('made2','made'),('real','dealt'),('dealt','made')): w,l,v,_,_=F.compare(m,s,V[a],V[b]); print(f'{a} against {b}: wins {w} losses {l} {F.verdict(w,l)}  ',' '.join(f"{n}{'+' if x>0 else '-'}" for n,x in zip(F.NAMES,v) if x))
