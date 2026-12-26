"""T144: quick score on half 0 only: the sixteen locked measures of T136, distance in units, capped at 10; and a few plain figures. python3 g12_dev.py"""
import sys,json,re,numpy as np,collections,math; sys.path.insert(0,'/home/claude/gen2/scripts'); import g11_engine as E; F=E.F; from g02_look import cut
C=collections.Counter; OK=re.compile('[a-wyz]+'); cl=lambda b:[[[w for w in l if OK.fullmatch(w)] for l in p] for p in b]; S='/home/claude/sim/test/'
MS=cl(json.load(open(S+'t121_ms.json'))['pages']); REF=F.Ref(MS); H={h:{i for i,s in enumerate(F.SIDES) if s['half']==h} for h in (0,1)}
_m={}
def target(h):
    if h not in _m: _m[h]=np.array(F.measure(MS,REF,H[h]))
    return _m[h]
UNIT=np.array(json.load(open(F.B+'work/t136_manuscript.json'))['s'])*math.sqrt(2)
def dev(b,h=0): v=np.array(F.measure(cl(b),REF,H[h])); return v,(v-target(h))/UNIT
def plain(b,h=0):
    L=[l for i in H[h] for l in cl(b)[i]]; W=[w for l in L for w in l]; n=len(W); c=C(W); X=[cut(w) for w in W]; f=C(a for a,_ in X); e=C(b for _,b in X); I=lambda q:-sum(v/n*math.log2(v/n) for v in q.values()); t=I(f)+I(e)-I(C(X)); top=lambda q:sum(v for _,v in q.most_common(10))/n
    return dict(n=n,types=len(c),once=sum(v==1 for v in c.values()),length=round(sum(len(w)*v for w,v in c.items())/n,2),Hfront=round(I(f),2),Hend=round(I(e),2),tie=round(t,2),front10=round(top(f),2),end10=round(top(e),2),vline=round(n/len([l for l in L if l]),1))
def show(nm,bs,h=0,verbose=True):
    d=[dev(b,h)[1] for b in bs]; m=np.mean(d,0); sc=np.minimum(abs(m),10).mean(); print(f'{nm:14s} score {sc:5.2f} within 2: {int((abs(m)<=2).sum()):2d}',' '.join(f'{x:+.0f}' for x in np.clip(m,-99,99)),plain(bs[0],h) if verbose else ''); return sc
if __name__=='__main__':
    print('order:',', '.join(F.NAMES)); print('manuscript half 0',plain(MS)); a=json.load(open(F.B+'work/t134_books.json')); n=json.load(open(S+'t125_books.json'))
    show('Baseline v1',a['S'][:3]); show('by place',a['byplace'][:3]); show('Naibbe refit',n['refit'][:3]); show('Naibbe A rec.',n['hisA'][:3])
    st=E.streams(); L=E.lists_for(st)
    for s in 'KSGLR': bs=[E.write(s,st,L,k)[0] for k in range(2)]; show(s,bs); c=E.write(s,st,L,0)[1]; print('      ',{k:round(100*v/c['vords']) for k,v in c.items()}); print('      ',' / '.join(' '.join(l) for l in bs[0][20][:3]))
