"""T141: recover a hidden order of sheets. usage: known"""
import sys; sys.path.insert(0,'/home/claude/fresh_20261223/scripts'); from t140_arrow import *; from t140_real import BL,STK,bysheet
from multiprocessing import Pool; from scipy.stats import spearmanr
LAY=bysheet(BL['Early plants']); SH=list(dict.fromkeys(k[1] for k in sorted(LAY)))
GER={'gart':german('gart'),'ortolf':german('ortolf'),'breslau':german('breslau')}
def make(kind,c,rng):
    true=list(rng.permutation(SH)); q={}; i=0
    for s in true:
        for k in sorted(k for k in LAY if k[1]==s): q[i,s]=LAY[k]; i+=1
    g=writer(q,c/100,rng,STK) if kind=='copy' else fill(q,GER[kind],int(rng.integers(max(1,len(GER[kind])-7300)))); return true,{s:[w for k in sorted(g) if k[1]==s for _,l in g[k] for w in l] for s in SH}
class Txt:
    def __init__(s,T): s.ks,s.seq,s.n,s.E=index({(i,k):[(0,T[k])] for i,k in enumerate(SH)}); 
    def ar(s,o): return arrow(s.seq,list(o),s.n,s.E)
def way_a(X):
    C=np.zeros((len(SH),X.n)); [np.add.at(C[i],q,1) for i,q in enumerate(X.seq)]; idf=np.log(len(SH)/(C>0).sum(0)); M=C/C.sum(1,keepdims=True)*idf; U,S,_=np.linalg.svd(M,full_matrices=False); Z=U[:,:10]*S[:10]; Z/=np.linalg.norm(Z,axis=1,keepdims=True); D2=(1-Z@Z.T); J=np.eye(len(SH))-1/len(SH); w,v=np.linalg.eigh(-J@(D2**2)@J/2); o=np.argsort(v[:,-1]); return o if X.ar(o)>=X.ar(o[::-1]) else o[::-1]
def way_b(X,rng,starts=6):
    best=(-9,None)
    for _ in range(starts):
        o=list(rng.permutation(len(SH))); f=X.ar(o); up=True
        while up:
            up=False
            for i in rng.permutation(len(SH)):
                r=[x for x in o if x!=i]; c=[(X.ar(r[:p]+[i]+r[p:]),p) for p in range(0,len(r)+1)]; g,p=max(c)
                if g>f+1e-9: o=r[:p]+[i]+r[p:]; f=g; up=True
        if f>best[0]: best=(f,o)
    return best
def rho(o,true): return spearmanr([list(o).index(i) for i in range(len(SH))],[true.index(s) for s in SH])[0]
def job(a):
    kind,c,s=a; rng=np.random.default_rng([141,c,s,len(kind)]); true,T=make(kind,c,rng); X=Txt(T); f,b=way_b(X,rng); return kind,c,rho(way_a(X),true),rho(b,true),X.ar([SH.index(t) for t in true]),f
if __name__=='__main__':
    A=[('copy',c,s) for c in(100,50,25,0) for s in range(10)]+[(g,0,s) for g in GER for s in range(5)]
    with Pool(2) as p: R=p.map(job,A,chunksize=1)
    pickle.dump(R,open(W+'t141_known.pkl','wb')); out=[]
    for kind,c in [('copy',c) for c in(100,50,25,0)]+[(g,0) for g in GER]:
        q=np.array([r[2:] for r in R if r[0]==kind and r[1]==c]); out.append([kind,c,round(float(np.median(q[:,0])),2),int((q[:,0]>0).sum()),round(float(np.median(q[:,1])),2),int((q[:,1]>0).sum()),len(q),round(float(np.median(np.abs(q[:,0]))),2),round(float(np.median(q[:,2])),3),round(float(np.median(q[:,3])),3)]); print(out[-1])
    csv.writer(open(B+'T141_reorder.csv','w')).writerows([['text','share copied %','A: likeness then arrow, middle correlation with the true order','A: direction right','B: arrow alone, middle correlation','B: direction right','texts','A: correlation ignoring direction','arrow at the true order','biggest arrow found']]+out)
