"""T132: a second count of the 25 checks, written from review_v1/pack1/2_HOW_EVERY_FIGURE_IS_COUNTED.md alone and run on the pack's own texts. python3 -I t132_recount.py PACK1 [out.csv]"""
import sys,re,math,random,collections,csv,os,statistics as st
from multiprocessing import Pool
P=sys.argv[1]; C=collections.Counter
SG=re.compile('ckh|cth|cph|cfh|ch|sh|.'); OK=re.compile('[a-wyz]+'); cache={}
def g(w):
    if w not in cache: cache[w]=SG.findall(w)
    return cache[w]
HS={'q':1,'t':1,'d':2,'o':2,'ch':3,'sh':3,'s':4,'y':4}
def H(c): n=sum(c.values()); return -sum(v/n*math.log2(v/n) for v in c.values())
def bits(p): return H(C(a for a,_ in p))+H(C(b for _,b in p))-H(C(p))
LAY=[r for r in csv.DictReader(open(P+'/texts/layout.tsv'),delimiter='\t')]
NEV='ci dh dn kk km kn kp lh ln pl pn pp pt tm tn tp tr tt yn'.split(); AV='cd ce eh hn ia kt pi pk pr ql qt rm sn sr yi'.split()
UP=[x.split('|') for x in 'ey|k ey|l y|ok n|al y|ot al|d s|or r|or ir|o dy|ot eo|d l|ol ey|ka ky|d r|sh n|sh n|ct l|ch r|ch dy|q or|ai dy|c or|a'.split()]; DN=[x.split('|') for x in 'dy|ol l|ot r|ok s|ok ey|o s|ot r|ot y|or dy|l dy|k y|ol n|ai o|ch y|sh ey|ch ey|sh ky|q'.split()]
def count(path,seed=1):
    R=random.Random(seed); raw=[l.split() for l in open(path).read().split('\n')[:len(LAY)]]; cl=[[w for w in l if OK.fullmatch(w)] for l in raw]; W=[w for l in cl for w in l]; n=len(W); o=[]
    sh=lambda x:R.sample(x,len(x)); mean=lambda f,k:sum(f() for _ in range(k))/k
    pr=C(w[i:i+2] for w in W for i in range(len(w)-1)); o.append(1e4*sum(pr[x] for x in NEV)/n); o.append(1e4*sum(pr[x] for x in AV)/n)
    b=lambda s:sum(w.startswith(s) for w in W); o.append(b('qok')/(b('qok')+b('qot'))-b('ok')/(b('ok')+b('ot')))
    o.append(bits([(min(3,len(m[0])),w[m.end()] if m.end()<len(w) else '$') for w in W for m in re.finditer('i+',w)]))
    o.append(sum('edy' in w for w in W)/sum(bool(re.search('ed[a-z]',w)) for w in W))
    con=lambda L,d:bits([(g(l[i-d])[-1],g(l[i])[0]) for l in L for i in range(d,len(l))])
    for d in (1,2): o.append(con(cl,d)-mean(lambda:con([sh(l) for l in cl],d),4))
    ent=[]; bys=collections.defaultdict(list)
    for i in range(1,len(raw)):
        if LAY[i]['side']==LAY[i-1]['side'] and LAY[i]['paragraph_start']=='0' and raw[i] and raw[i-1]: bys[LAY[i]['side']].append((g(raw[i-1][-1])[-1],g(raw[i][0])[0]))
    allp=[x for v in bys.values() for x in v]
    def lb(): q=[]; [q.extend(zip([a for a,_ in v],sh([b for _,b in v]))) for v in bys.values()]; return bits(q)
    o.append(bits(allp)-mean(lb,20))
    def pc(L,S): return sum(l[i-1].endswith(a) and l[i].startswith(c) for l in L for i in range(1,len(l)) for a,c in S)
    for S in (UP,DN): o.append(pc(cl,S)/mean(lambda:pc([sh(l) for l in cl],S),6))
    eq=lambda L,d:sum(l[i]==l[i-d] for l in L for i in range(d,len(l)))
    for d in (1,2): o.append(eq(cl,d)/mean(lambda:eq([sh(l) for l in cl],d),6))
    sd=collections.defaultdict(list)
    for r,l in zip(LAY,cl): sd[r['side']]+=l
    F=[v for v in sd.values() if len(v)>=70]
    def band(S,lo,hi): a=t=0; \
        [None for _ in ()]; return sum(sum(x==y for x,y in zip(s,s[d:])) for s in S for d in range(lo,hi+1))/sum(max(0,len(s)-d) for s in S for d in range(lo,hi+1))
    for lo,hi in ((2,5),(6,16),(17,64)): o.append(band(F,lo,hi)/mean(lambda:band([sh(s) for s in F],lo,hi),3))
    fam=lambda w:(g(w)[0],g(w)[-1],min(4,(len(g(w))+1)//2)); M=[C(map(fam,s)) for s in F]; T=sum(M,C()); N=sum(map(len,F)); wi=sum(v*(v-1) for m in M for v in m.values())/sum(len(s)*(len(s)-1) for s in F); ac=(sum(v*v for v in T.values())-sum(v*v for m in M for v in m.values()))/(N*N-sum(len(s)**2 for s in F)); o.append(wi/ac)
    pl=[('f' if i==0 else 'l' if i==len(l)-1 else 'i',g(w)[0],g(w)[-1]) for l in cl if len(l)>2 for i,w in enumerate(l)]; o.append(bits([(a,b_) for a,b_,_ in pl])); o.append(bits([(a,c) for a,_,c in pl]))
    J=[]
    for i in range(1,len(raw)):
        if LAY[i]['side']==LAY[i-1]['side'] and LAY[i]['paragraph_start']=='0' and raw[i] and raw[i-1]:
            a,c=g(raw[i-1][0])[0],g(raw[i][0])[0]
            if a in HS and c in HS: J.append((a,c))
    o.append(sum(HS[a]==HS[c] for a,c in J)/len(J))
    def odds(sig,house):
        x=[HS[c]==house for a,c in J if a==sig]; y=[HS[c]==house for a,c in J if a!=sig and HS[a]!=house]; od=lambda z:sum(z)/(len(z)-sum(z)); return od(x)/od(y)
    o.append(odds('q',3)); o.append(odds('y',2))
    ps=[g(l[0])[0] for r,l in zip(LAY,raw) if r['paragraph_start']=='1' and l]; ot=[g(w)[0] for r,l in zip(LAY,raw) for i,w in enumerate(l) if not(r['paragraph_start']=='1' and i==0)]
    o.append(sum(x in tuple('ktpf') for x in ps)/len(ps))
    for a,c in ('tk','pf'): s=lambda z:z.count(a)/(z.count(a)+z.count(c)); o.append(s(ps)-s(ot))
    x=[len(w) for w in W]; m=sum(x)/n; o.append((sum((x[i]-m)*(x[i-1]-m) for i in range(1,n))/(n-1))/(sum((v-m)**2 for v in x)/n)); return o
ONE={9,10,12,13,14,15,16,20,21}
def held(k,v,m):
    if k<=2: return v<=5
    if k in(7,8): return abs(v)<=.02
    if k==11: return abs(v-1)<=.1
    b=1 if k in ONE else 0; return 2/3<=(v-b)/(m-b)<=1.5
if __name__=='__main__':
    SETS=['build','naibbe_published','naibbe_A_recipe','naibbe_refitted','dealt_by_place']; ms=count(P+'/texts/manuscript.txt'); V={}
    with Pool(2) as p:
        for s in SETS: V[s]=p.starmap(count,[(f'{P}/texts/{s}/{f}',i+2) for i,f in enumerate(sorted(os.listdir(f'{P}/texts/{s}')))])
    rows=[['check','manuscript']+[x for s in SETS for x in (s,s+' SD',s+' held')]]; T=C(); Q=C()
    for k in range(25):
        r=[k+1,ms[k]]
        for s in SETS: v=[o[k] for o in V[s]]; h=held(k+1,st.mean(v),ms[k]); T[s]+=h; Q[s]+=h and not(k+1==8 or 17<=k+1<=24); r+=[st.mean(v),st.stdev(v),int(h)]
        rows.append(r)
    print('held of 25',dict(T)); print('held, the 16 not about lines',{s:Q[s] for s in SETS})
    if len(sys.argv)>2: csv.writer(open(sys.argv[2],'w')).writerows(rows)
