"""T113 scores for one section: card (24), third yardstick (15), length guard, tie to next ending. usage: t113_score.py SEC"""
import sys,os; A_=list(sys.argv); sec=A_[1]; os.environ['SECN']=sec
src=open('/home/claude/fresh_20261223/scripts/t112_gen10.py').read().split("\nif __name__")[0].replace("ARGV=list(sys.argv)","ARGV=['x','%s','x']"%sec); exec(src)
exec(open(BASE+'scripts/t112_tie_next.py').read().split("def ex(PG")[1].join(["def ex(PG",""]).split("v,s=ex(C.PG)")[0])
def rd(p):
    L=[l.split() for l in open(p).read().split('\n')]; o=[];i=0
    for pg in C.PG: o.append(L[i:i+len(pg)]); i+=len(pg)
    return o
def quim(regs,s):
    d={}
    for r in regs:
        for pg,li,ws in pickle.load(open(BASE+f'work/t113/w_{r}_{s}.pkl','rb')): d[pg,li]=ws
    return [[d.get((f,i),[]) for i in range(len(pg))] for f,pg in zip(C.names,C.PG)]
A={}
for n in ('nocopy','cut','cutnocopy'): A['Quimpu, '+n]=[quim([n+'odd',n+'even'],s) for s in range(1,6)]
R={}
for k,T in A.items():
    Z=[C.z(W)[0] for W in T]; a=[total(z) for z in Z]; b=[total(NV.z(W)) for W in T]; g=np.mean([(lens(W)-LM)/LU for W in T],0); t=[ex(W)[0] for W in T[:5]]; m={q:float(np.mean([z[q] for z in Z])) for q in Z[0]}
    R[k]=dict(card=a,naive=b,len=g,tie=t,z=m,within=sum(abs(v)<=2 for v in m.values()),types=np.mean([len({w for pg in W for l in pg for w in l if WOK.fullmatch(w)}) for W in T]))
    print(f"{sec:8s} {k:16s} card {np.mean(a):.2f} ({np.std(a,ddof=1):.2f}) in2 {R[k]['within']:2d} | third {np.mean(b):.2f} ({np.std(b,ddof=1):.2f}) | len {np.round(g,1)} | tie {np.mean(t):+.3f} | types {R[k]['types']:.0f} | worst",[(q,round(v,1)) for q,v in sorted(m.items(),key=lambda x:-abs(x[1]))[:7]],flush=True)
pickle.dump(R,open(BASE+f'work/t113/small_{sec}.pkl','wb'))
