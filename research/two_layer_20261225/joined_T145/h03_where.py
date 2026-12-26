"""T145: what holds it back? (a) spelled words left out; (b) free vords mixed in: real vords dealt by place put in at a share, the best any padding could do"""
from h02_try import *; import kp
if __name__=='__main__':
    st=sources(); one={s:Sheet(v) for s,v in st.items()}; h=V.H[0]; sw=dict(lone=1)
    def nospell(i):
        s=kp2.SPELL; kp2.SPELL=(); r=book2(st,one,60+i,sw,pick=h); kp2.SPELL=s; return r
    bp=json.load(open(F.B+'work/t134_books.json'))['byplace']
    pool={}
    for b in bp[:6]:
        for i in h:
            for y,l in enumerate(b[i]):
                for j,w in enumerate(l): pool.setdefault((SEC[i],'P' if j==0 and F.SIDES[i]['para'][y] else 'L' if j==0 else 'E' if j==len(l)-1 else kp2.place(l[j-1],False,False)),[]).append(w)
    def mix(q): 
        def f(i):
            b=book2(st,one,60+i,sw,pick=h)[0]; R=random.Random(i); o=[]
            for k,p in enumerate(b):
                P=[]
                for y,l in enumerate(p):
                    t=[]
                    for j,w in enumerate(l):
                        if R.random()<q: w=R.choice(pool[SEC[k],'P' if j==0 and F.SIDES[k]['para'][y] else 'L' if j==0 else 'E' if j==len(l)-1 else kp2.place(t[-1],False,False)])
                        t.append(w)
                    P.append(t)
                o.append(P)
            return o,C()
        return f
    A={'joined':lambda i:book2(st,one,60+i,sw,pick=h),'no spelled words':nospell}|{f'{int(100*q)}% free vords':mix(q) for q in(.15,.33,.5,.67,.85,1.)}
    B={k:[f(i) for i in range(3)] for k,f in A.items()}; Rr=g42.raw(dict({k:[b[0] for b in v] for k,v in B.items()},ms=[V.MS]*6),'h03',h); T=Rr['ms'].mean(0); D=g42.dist(Rr,T); json.dump({k:[[p for i,p in enumerate(b[0]) if i in h] for b in v] for k,v in B.items()},open('/home/claude/gen2/work/h03.json','w'))
    for k in B:
        d=np.mean([V.dev(b[0])[1] for b in B[k][:2]],0); g=Rr[k].mean(0)-T; print(f"{k:20s} 42: {D[k].mean():.2f} ({D[k].std(ddof=1):.2f})  16: {np.minimum(abs(d),10).mean():.2f}",'|',' '.join(f'{g42.K[j]}{g[j]:+.1f}' for j in np.argsort(-abs(g))[:5]))
