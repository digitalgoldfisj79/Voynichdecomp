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
os.makedirs(BASE+'work/t113/txt',exist_ok=True); A={}
A['Quimpu, whole']=[quim(['whole'],s) for s in range(1,11)]; A['Quimpu, halves']=[quim(['odd','even'],s) for s in range(1,11)]
A['ours']=[rd(p) for p in sorted(glob.glob(BASE+f'work/t112_txt/{sec}@Qwin - *.txt'))]
A['Naibbe refitted']=[rd(p) for p in sorted(glob.glob(BASE+f'work/t90_txt/{sec}_refit - *.txt'))]
for k,t in(('Quimpu, whole','qwhole'),('Quimpu, halves','qhalves')):
    for i,W in enumerate(A[k]): open(BASE+f'work/t113/txt/{sec}@{t} - {i:02d}.txt','w').write('\n'.join(' '.join(w for w in l if WOK.fullmatch(w)) for pg in W for l in pg)+'\n')
cov=sum(len(l) for pg in A['Quimpu, whole'][0] for l in pg)/sum(1 for pg in C.PG for l in pg for w in l if WOK.fullmatch(w)); R={}
print(sec,'layout filled',round(cov,3))
for k,T in A.items():
    Z=[C.z(W)[0] for W in T]; a=[total(z) for z in Z]; b=[total(NV.z(W)) for W in T]; g=np.mean([(lens(W)-LM)/LU for W in T],0); t=[ex(W)[0] for W in T[:5]]; m={q:float(np.mean([z[q] for z in Z])) for q in Z[0]}
    R[k]=dict(card=a,naive=b,len=g,tie=t,z=m,within=sum(abs(v)<=2 for v in m.values()),types=np.mean([len({w for pg in W for l in pg for w in l if WOK.fullmatch(w)}) for W in T]))
    print(f"{sec:8s} {k:16s} card {np.mean(a):.2f} ({np.std(a,ddof=1):.2f}) in2 {R[k]['within']:2d} | third {np.mean(b):.2f} ({np.std(b,ddof=1):.2f}) | len {np.round(g,1)} | tie {np.mean(t):+.3f} | types {R[k]['types']:.0f} | worst",[(q,round(v,1)) for q,v in sorted(m.items(),key=lambda x:-abs(x[1]))[:7]],flush=True)
R['ms']=dict(types=len({w for pg in C.PG for l in pg for w in l if WOK.fullmatch(w)}),tie=ex(C.PG))
# the manuscript's own halves, each scored against the other half
h=[]; g=_r.Random(4)
for r in range(6):
    fo=sorted({FOL(f) for f in C.names}); g.shuffle(fo); X=set(fo[::2]); ii=[i for i,f in enumerate(C.names) if FOL(f) in X]; jj=[i for i in range(len(C.names)) if i not in ii]; c=Card.__new__(Card); c.names=[C.names[i] for i in ii]; c.paras=[C.paras[i] for i in ii]; c.m=raw([C.names[i] for i in jj],[C.PG[i] for i in jj],[C.paras[i] for i in jj]); c.u={k:v*(2 if 'used' in k else math.sqrt(2)) for k,v in C.u.items()}; z=c.z([C.PG[i] for i in ii])[0]; h.append((total(z),sum(abs(v)<=2 for v in z.values())))
R['halves']=h; print(sec,'manuscript half against half: card',np.mean([x[0] for x in h]).round(2),'within 2, one draw at a time',[x[1] for x in h],'| different vords',R['ms']['types'],'tie',round(R['ms']['tie'][0],3))
pickle.dump(R,open(BASE+f'work/t113/score_{sec}.pkl','wb'))
