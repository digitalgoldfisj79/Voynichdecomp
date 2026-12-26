from g30_book import *; import g12_dev as V, g42, numpy as np, sys
def panel(arms,h=0,nb=2,tag='kp',cmp_=None):
    B={k:[f(i) for i in range(nb)] for k,f in arms.items()}; R=g42.raw(dict({k:[b[0] for b in v] for k,v in B.items()},ms=[V.MS]*4,**(cmp_ or {})),tag,V.H[h] if h is not None else None); T=R['ms'].mean(0); D=g42.dist(R,T)
    for k in list(B)+list(cmp_ or {}):
        bs=[b[0] for b in B[k]] if k in B else cmp_[k]; d=np.mean([V.dev(b,h)[1] for b in bs],0); p=V.plain(bs[0],h); g=R[k].mean(0)-T
        print(f"{k:22s} 16: {np.minimum(abs(d),10).mean():5.2f} ({int((abs(d)<=2).sum())})  42: {D[k].mean():5.2f} ({D[k].std(ddof=1) if len(D[k])>1 else 0:.2f}) types {p['types']} once {p['once']} len {p['length']} vline {p['vline']}",' '.join(f'{x:+.0f}' for x in d),'|',' '.join(f'{g42.K[j]}{g[j]:+.1f}' for j in np.argsort(-abs(g))[:5]))
    return B,D
if __name__=='__main__':
    import functools; st=sources(); sh={s:Sheet(v) for s,v in st.items()}; w=kp.vords
    def capped(c): 
        def f(i):
            kp.vords=lambda items,S,ct,off=OFF,cap=6:w(items,S,ct,off,c); r=book(st,sh,i+40); kp.vords=w; return r
        return f
    panel({'cap 6':capped(6),'cap 7':capped(7),'cap 8':capped(8),'cap 9':capped(9)},nb=3)
