"""T144: crossed runs. Same source under every setting, every source under one setting; Baseline v1 and Kinds and Places v1; beside the manuscript's own sections.
Distance: Jensen-Shannon, bits, 1,800 vords a side, mean of 6 draws, less the floor (two draws from the same text)"""
import json,re,sys,random,itertools,csv,numpy as np; sys.path.insert(0,'/home/claude/gen2/scripts'); from g30_book import *; from g02_look import cut; import g12_dev as V
B='/home/claude/fresh_20261223/'; g={}; exec(open(B+'scripts/t130_scribe.py').read(),g); N=1800; R=random.Random(7)
def js(a,b):
    a,b=C(a),C(b); n,m=sum(a.values()),sum(b.values()); s=0
    for k in set(a)|set(b):
        p,q=a[k]/n,b[k]/m; r=(p+q)/2
        s+=(p*np.log2(p/r) if p else 0)/2+(q*np.log2(q/r) if q else 0)/2
    return s
U=dict(fronts=lambda w:cut(w)[0],endings=lambda w:cut(w)[1],vords=lambda w:w)
def dist(X,Y):
    o={}
    for u,f in U.items():
        x=[f(w) for w in X]; y=[f(w) for w in Y]; d=np.mean([js(R.sample(x,N),R.sample(y,N)) for _ in range(6)]); fl=[]
        for z in(x,y):
            for _ in range(6): q=R.sample(z,min(len(z),2*N)); h=len(q)//2; e=js(q[:h],q[h:2*h]); fl.append(e*h/N)
        o[u]=d-np.mean(fl)
    return o
ms={k:[w for i,s in enumerate(SEC) if s==k for l in V.MS[i] for w in l] for k in('herbalA','pharma','herbalB','stars','baths')}; print({k:len(v) for k,v in ms.items()})
S5=['herbalA','pharma','stars','baths','rosettes']; SRC=dict(herbalA='herbal',pharma='recipes',stars='star medicine',baths='baths and women',rosettes='nature')
# --- Baseline v1: tables of setting s, words of source r (their rank order is all that a source brings)
def v1(setting,source,seed):
    q=random.Random(seed); T=json.load(open(B+f'work/t130_print_{setting}.json')); D=json.load(open(B+f'work/t119_{source}.json')); gr=list(D['words'])[0]; blocks=D['seq'][gr] if gr in D['seq'] else list(D['seq'].values())[0]; ranks=[r for b in blocks for r in b]; a=q.randrange(len(ranks)); st=T['strip']; notes=[st[r%len(st)] for r in (ranks[a:]+ranks)[:9000]]
    out=[]; d=lambda *_:(q.randint(1,6),q.randint(1,6)); k=0
    while sum(map(len,out))<4200: o,nx=g['page'](T,[(y%6==0,10) for y in range(24)],notes[k:],d,lambda *_:q.randint(1,6)<=4); k+=nx; out+=o
    return [w for l in out for w in l]
def new(card,source,seed):
    it=ST[source]; sh=Sheet(it,card); q=random.Random(seed); a=q.randrange(len(it)); ct=C(); out=[]; p=a
    def feed():
        nonlocal p
        while True: yield it[p%len(it)]; p+=1
    while sum(map(len,out))<4200: out+=write_side(feed(),sh,[y%6==0 for y in range(24)],[55.]*24,ct)
    return [w for l in out for w in l]
ST=sources(); rows=[['system','what is held fixed','what changes','fronts','endings','vords','pairs']]
def avg(L): return {u:float(np.mean([x[u] for x in L])) for u in U}
def put(a,b,c,L): m=avg(L); rows.append([a,b,c]+[round(m[u],3) for u in U]+[len(L)]); print(f'{a:22s}{b:38s}{c:26s}',' '.join(f'{u} {m[u]:.3f}' for u in U),len(L)); return m
P=itertools.combinations
msB=put('manuscript','language B','section',[dist(ms[a],ms[b]) for a,b in P(('herbalB','stars','baths'),2)]); msA=put('manuscript','language A','section',[dist(ms['herbalA'],ms['pharma'])]); msAB=put('manuscript','','language, A against B',[dist(ms[a],ms[b]) for a in('herbalA','pharma') for b in('herbalB','stars','baths')])
E={(s,r):v1(s,r,1) for s in('herbalA','pharma','stars','baths','herbalB') for r in S5}
a1=put('Baseline v1','one setting','source',[dist(E[s,a],E[s,b]) for s in('herbalA','stars','baths') for a,b in P(S5,2)]); put('Baseline v1','one source, language B','section setting',[dist(E[a,r],E[b,r]) for r in S5[:3] for a,b in P(('herbalB','stars','baths'),2)]); put('Baseline v1','one source','setting, A against B',[dist(E[a,r],E[b,r]) for r in S5[:3] for a in('herbalA','pharma') for b in('herbalB','stars','baths')])
K={(c,r):new(c,r,1) for c in('all','A','B') for r in S5}; put('Kinds and Places v1','same source, another stretch','nothing else',[dist(new('all',r,1),new('all',r,2)) for r in S5]); a2=put('Kinds and Places v1','one card','source',[dist(K['all',a],K['all',b]) for a,b in P(S5,2)]); a3=put('Kinds and Places v1','one source','card A against card B',[dist(K['A',r],K['B',r]) for r in S5]); put('Kinds and Places v1','','source and card both',[dist(K['A',a],K['B',b]) for a in S5 for b in S5 if a!=b])
# signs only, so that spelled names do not count: do the shares of the kinds move with the source?
ref={u:(msB[u]*3+msA[u])/4 for u in U}
print('share of the manuscript\'s same-language distance that a change of SOURCE alone gives: Baseline v1',{u:round(a1[u]/ref[u],2) for u in U},'| new',{u:round(a2[u]/ref[u],2) for u in U}); print('share of A against B that the card alone gives, new:',{u:round(a3[u]/msAB[u],2) for u in U},'source alone',{u:round(a2[u]/msAB[u],2) for u in U})
csv.writer(open('/home/claude/gen2/out/T144_crossed_runs.csv','w')).writerows(rows)
# does each manuscript section sit nearest to the text written from ITS kind of source?
hit=0; print('manuscript section -> nearest source (endings + fronts), one card')
for s in('herbalA','herbalB','pharma','stars','baths'):
    d={r:sum(dist(ms[s],K['all',r])[u] for u in('fronts','endings')) for r in S5}; b=min(d,key=d.get); print('  ',s,'->',SRC[b],{SRC[k]:round(v,2) for k,v in d.items()})
