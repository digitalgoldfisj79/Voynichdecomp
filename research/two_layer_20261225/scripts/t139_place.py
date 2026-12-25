"""T139: place of a set of pages between early plants (0) and jars (1). usage: dev | held | real"""
import sys,json,pickle,collections,numpy as np
sys.path.insert(0,'/home/claude/fresh_20261223/scripts'); from t139_data import load,OK
B='/home/claude/fresh_20261223/work/t139/'; N=846; S,_=load(); INNER=False
CUTS={'first 1':lambda w:[w[:1]],'first 2':lambda w:[w[:2]],'last 1':lambda w:[w[-1:]],'last 2':lambda w:[w[-2:]],'last 3':lambda w:[w[-3:]],'whole vord':lambda w:[w],'letter pairs':lambda w:[a+b for a,b in zip('^'+w,w+'$')]}
def lines(sheet,inner):
    o=[]
    for f,ls in sheet.items():
        for st,l in ls:
            if inner and st: continue
            l=l[1:-1] if inner else l; l=[w for w in l if OK.fullmatch(w)]
            if l: o.append(l)
    return o
class World:
    def __init__(s,inner=False,late=False):
        s.L={g:{k:lines(p,inner) for k,p in d.items()} for g,d in S.items() if g!='late' or late}; s.C={}
        for c,f in CUTS.items():
            ix={}; s.C[c]=(ix,{})
            for g in s.L:
                for k,ls in s.L[g].items(): s.C[c][1][g,k]=[[ix.setdefault(u,len(ix)) for w in l for u in f(w)] for l in ls]
    def vec(s,c,key,sel=None):
        v=np.zeros(len(s.C[c][0])); ls=s.C[c][1][key]
        for i in (range(len(ls)) if sel is None else sel): np.add.at(v,ls[i],1)
        return v
def place(W,c,x,early,jars,rng,K=60,jl=None):
    """x: count vector; early, jars: reference sheets. Jars are halved by line-blocks within sheet when under four sheets"""
    E=np.array([W.vec(c,('early',k)) for k in early]); J=[]; 
    for k in jars:
        n=len(W.C[c][1]['jars',k]); b=np.array_split(np.arange(n),4); J+= [W.vec(c,('jars',k),i) for i in b]
    J=np.array(J); h=lambda v:np.sqrt(v/max(v.sum(),1)); X=h(x); a=d=0
    for _ in range(K):
        e=rng.permutation(len(E)); j=rng.permutation(len(J)); e1,e2=h(E[e[:len(E)//2]].sum(0)),h(E[e[len(E)//2:]].sum(0)); j1,j2=h(J[j[:len(J)//2]].sum(0)),h(J[j[len(J)//2:]].sum(0))
        for (u,v,p,q) in ((e1,j1,e2,j2),(e2,j2,e1,j1)): a+=(X-u)@(q-p); d+=(v-u)@(q-p)
    return a/d
def pick(W,g,keys,n,rng):
    al=[(k,i) for k in keys for i in range(len(W.L[g][k]))]; al=[al[i] for i in rng.permutation(len(al))]; o=collections.defaultdict(list); t=0
    for k,i in al:
        if t>=n: break
        o[g,k].append(i); t+=len(W.L[g][k][i])
    return o
def standin(W,s,earlyset,jarset,rng):
    X=list(rng.choice(earlyset,2,replace=False)); Y=str(rng.choice(jarset)); sel={}
    if s<1: sel.update(pick(W,'early',[str(k) for k in X],(1-s)*N,rng))
    if s>0: sel.update(pick(W,'jars',[Y],s*N,rng))
    er=[k for k in W.L['early'] if s==1 or k not in X]; jr=[k for k in W.L['jars'] if s==0 or k!=Y]
    if s==0: jr=[k for k in W.L['jars'] if k!=Y]      # same reference as the other steps
    if s==1: er=[k for k in W.L['early'] if k not in X]
    return sel,er,jr
SS=(0,.25,.5,.75,1); DEV=('ABC',['S2']); HELD=('DEFG',['O2','S1'])
def job(a):
    stage,s,r,inner=a; W=WW[inner]; rng=np.random.default_rng([139,{'dev':0,'held':1}[stage],int(s*4),r,int(inner)]); q,js=DEV if stage=='dev' else HELD; es=[k for k in W.L['early'] if k[0] in q]; sel,er,jr=standin(W,s,es,js,rng)
    return s,[place(W,c,sum(W.vec(c,k,i) for k,i in sel.items()),er,jr,rng) for c in CUTS]
def curve(stage,R=200,inner=False):
    from multiprocessing import Pool
    with Pool(2) as p: o=p.map(job,[(stage,s,r,inner) for s in SS for r in range(R)],chunksize=10)
    return {s:np.array([v for t,v in o if t==s]) for s in SS}
def show(D):
    for j,c in enumerate(CUTS): print(f'{c:13s}',' | '.join('%5.2f (%5.2f %5.2f)'%(np.median(D[s][:,j]),*np.percentile(D[s][:,j],[2.5,97.5])) for s in SS),'| gap/spread %.1f'%((D[1][:,j].mean()-D[0][:,j].mean())/np.sqrt((D[0][:,j].var()+D[1][:,j].var())/2)))
WW={}
if __name__=='__main__':
    import os; os.makedirs(B,exist_ok=True); st=sys.argv[1]; WW[False]=World(); WW[True]=World(True)
    if st in('dev','held'): D=curve(st); show(D); pickle.dump(D,open(B+st+'.pkl','wb'))
