"""T139 repaired: two ends only, spread between sheets. usage: held2 | real"""
import sys,itertools,pickle,json,re,collections,numpy as np
from scipy.stats import t as T
sys.path.insert(0,'/home/claude/fresh_20261223/scripts'); import t139_data as D0; from t139_data import OK,B as R0
from t139_place import CUTS
OUT=R0+'work/t139/'
def allsheets():
    """every sheet: (illustration, language, hand, sheet) -> sides"""
    H={}
    import csv
    for l in open(R0+'ext_zl3b/ZL3b-n.txt',encoding='latin-1'):
        m=re.match(r'<(f\d+[rv]\d*)>\s+<! (.*)>',l)
        if m: H[m[1]]={k:v for k,v in re.findall(r'\$(\w)=(\w+)',m[2])}
    LAY=list(csv.DictReader(open(R0+'review_v1/pack1/texts/layout.tsv'),delimiter='\t')); T_=[l.split() for l in open(R0+'review_v1/pack1/texts/manuscript.txt').read().split('\n')[:len(LAY)]]; o=collections.defaultdict(lambda:collections.defaultdict(list))
    for a,l in zip(LAY,T_):
        h=H.get(a['folio'])
        if h: o[h['I'],h.get('L'),h.get('H')][h['Q']+h['B']].append((a['folio'],int(a['paragraph_start']),l))
    return o
def counts(sheets,cut,inner=False):
    """sheets: dict name -> [(folio, start, line)] ; returns name -> count vector over 4 blocks"""
    f=CUTS[cut]; ix={}; r={}
    for k,ls in sheets.items():
        q=[]
        for fo,st,l in ls:
            if inner and st: continue
            l=[w for w in (l[1:-1] if inner else l) if OK.fullmatch(w)]
            if l: q.append([ix.setdefault(u,len(ix)) for w in l for u in f(w)])
        r[k]=q
    V={}
    for k,q in r.items():
        M=np.zeros((4,len(ix)))
        for b,part in enumerate(np.array_split(np.arange(len(q)),4)):
            for i in part: np.add.at(M[b],q[i],1)
        V[k]=M
    return V
h=lambda v:np.sqrt(v/max(v.sum(),1))
def read(x,E,J,rng,K=60):
    """x counts; E, J lists of 4-block matrices. A side with under six sheets is halved by blocks, else by sheets"""
    pe=np.concatenate(E) if len(E)<6 else np.array([m.sum(0) for m in E]); pj=np.concatenate(J) if len(J)<6 else np.array([m.sum(0) for m in J]); X=h(x); a=d=0
    for _ in range(K):
        e=rng.permutation(len(pe)); j=rng.permutation(len(pj)); e1,e2=h(pe[e[:len(pe)//2]].sum(0)),h(pe[e[len(pe)//2:]].sum(0)); j1,j2=h(pj[j[:len(pj)//2]].sum(0)),h(pj[j[len(pj)//2:]].sum(0))
        for u,v,p,q in ((e1,j1,e2,j2),(e2,j2,e1,j1)): a+=(X-u)@(q-p); d+=(v-u)@(q-p)
    return a/d
def ends(E,J,rng):
    n0,n1=len(E),len(J); r0=np.array([read(E[i].sum(0),E[:i]+E[i+1:],J,rng) for i in range(n0)]); r1=np.array([read(J[i].sum(0),E,J[:i]+J[i+1:],rng) for i in range(n1)]); s0=r0.std(ddof=1); sp=np.sqrt((((r0-r0.mean())**2).sum()+((r1-r1.mean())**2).sum())/(n0+n1-2))
    w0=T.ppf(.975,n0-1)*s0*np.sqrt(1/2+1/n0); w1=T.ppf(.975,n0+n1-2)*sp*np.sqrt(1/2+1/n1); return (r0.mean()-w0,r0.mean()+w0),(r1.mean()-w1,r1.mean()+w1),r0,r1
def verdict(x,E,J,rng): a,b,r0,r1=ends(E,J,rng); v=read(x,E,J,rng); return v,a,b,int(v>a[1]),int(v<b[0]),r0,r1
if __name__=='__main__' and sys.argv[1]=='held2':
    A=allsheets(); G={'Herbal B':A['H','B','2'],'Baths':A['B','B','2'],'Stars':A['S','B','3']}; print({k:{s:sum(len([w for w in l if OK.fullmatch(w)]) for _,_,l in ls) for s,ls in d.items()} for k,d in G.items()}); rng=np.random.default_rng(1392); res=[]
    for cut in ('whole vord','last 3','letter pairs'):
        for a,b in itertools.permutations(G,2):
            V=counts({(g,k):v for g in(a,b) for k,v in G[g].items()},cut); e=[k for k in V if k[0]==a]; j=[k for k in V if k[0]==b]
            for r in range(30):
                pj=[j[i] for i in rng.permutation(len(j))]; pe=[e[i] for i in rng.permutation(len(e))]; J=[V[k] for k in pj[:3]]
                for kind,x,E in (('jars',V[pj[3]].sum(0)+V[pj[4]].sum(0),[V[k] for k in pe]),('plants',V[pe[0]].sum(0)+V[pe[1]].sum(0),[V[k] for k in pe[2:]]),('half',V[pe[0]].sum(0)+V[pj[3]].sum(0),[V[k] for k in pe[1:]])):
                    v=verdict(x,E,J,rng); res.append((cut,a,b,kind,v[0],v[3],v[4]))
        q=[x for x in res if x[0]==cut]; f=lambda kind,i,w=None:np.mean([x[i] for x in q if x[3]==kind and (w is None or x[1:3]==w)]); print(cut,'| FALSE ALARM end 0 (really plants, called time) %.3f'%f('plants',5),'| end 1 (really jars, called subject) %.3f'%f('jars',6),'| really jars seen as not plants %.2f'%f('jars',5),'| really plants seen as not jars %.2f'%f('plants',6),'| half and half: not plants %.2f not jars %.2f both %.2f'%(f('half',5),f('half',6),np.mean([x[5]*x[6] for x in q if x[3]=='half'])))
        for w in itertools.permutations(G,2): print('   ',w,'false alarms %.2f %.2f'%(f('plants',5,w),f('jars',6,w)),'readings plants %.2f half %.2f jars %.2f'%tuple(np.median([x[4] for x in q if x[3]==k and x[1:3]==w]) for k in('plants','half','jars')))
    pickle.dump(res,open(OUT+'held2.pkl','wb'))
