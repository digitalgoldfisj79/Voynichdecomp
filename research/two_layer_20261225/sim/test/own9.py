import os,sys,json; BASE='/home/claude/fresh_20261223/'; os.environ['SECN']='stars'; exec(open(BASE+'scripts/t112_lib.py').read()); X=json.load(open('/home/claude/sim/test/own9.json')); S=list(X)
real={};other={}
for s in S:
    H=json.load(open(BASE+f'work/t119_{s}.json'))['halves']; g_=lambda h:[w for *_,tx in h['pages'] for l in tx for w in l.split() if WOK.fullmatch(w)]; real[s],other[s]=g_(H[0]),g_(H[1])
CUT={'whole vords':lambda w:w,'first two glyphs':lambda w:''.join(gl(w)[:2]),'last two glyphs':lambda w:''.join(gl(w)[-2:])}; M=min(min(len(real[s]),len(other[s]),len(X[s][0])) for s in S); print('vords a draw',M); g=np.random.default_rng(119); rows=[]
def dist(x,y,f,R=8): return float(np.mean([jsx([f(x[i]) for i in g.choice(len(x),M,False)],[f(y[i]) for i in g.choice(len(y),M,False)]) for _ in range(R)]))
T={'build':0,'real other half':0}
for c,f in CUT.items():
    for who in T:
        ok=0
        for a in S:
            v={b:(np.mean([dist(x,real[b],f,3) for x in X[a]]) if who=='build' else dist(other[a],real[b],f)) for b in S}; n=min(v,key=v.get); ok+=n==a; rows.append([c,who,a]+[round(v[b],4) for b in S]+[n]); 
            if n!=a: print('   ',c,who,a,'nearest',n,round(v[n],3),'own',round(v[a],3))
        T[who]+=ok; print(c,who,'own nearest',ok,'of',len(S))
print(T,'of 27'); import csv; csv.writer(open(BASE+'T119_own_section.csv','w')).writerows([['cut','writing by','of section']+['to real '+s for s in S]+['nearest']]+rows)
