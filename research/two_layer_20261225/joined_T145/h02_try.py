from g30_book import *; import kp2, g42, g12_dev as V, numpy as np, json, sys
LANG=dict(herbalA='A',pharma='A',herbalB='B',baths='B',stars='B',rosettes='B',astro='all',zodiac='all',text='all')
def book2(st,sh,seed,sw={},cap=7,pick=None):
    R=random.Random(seed); ct=C(); at={}; pages=[]
    for i,S in enumerate(F.SIDES):
        s=SEC[i]
        if pick is not None and i not in pick: pages.append([[] for _ in S['para']]); continue
        v=st[s]; at.setdefault(s,R.randrange(len(v)))
        def feed():
            while True: x=v[at[s]%len(v)]; at[s]+=1; yield x
        pages.append(kp2.write_side2(feed(),sh[s],S['para'],kp.WD['free'][i],ct,sw,cap))
    return pages,ct
if __name__=='__main__':
    st=sources(); one={s:Sheet(v) for s,v in st.items()}; two={s:Sheet(v,LANG[s]) for s,v in st.items()}; h=V.H[0]
    A={'K&P v1 (as frozen)':lambda i:book(st,one,60+i,pick=h),'form by place':lambda i:book2(st,one,60+i,{},pick=h),'form + lone not after y':lambda i:book2(st,one,60+i,dict(lone=1),pick=h),'form, two cards':lambda i:book2(st,two,60+i,{},pick=h),'form + lone, two cards':lambda i:book2(st,two,60+i,dict(lone=1),pick=h),'form + lone, cap 8':lambda i:book2(st,one,60+i,dict(lone=1),cap=8,pick=h)}
    B={k:[f(i) for i in range(4)] for k,f in A.items()}; a=json.load(open(F.B+'work/t134_books.json'))['S'][:4]; Rr=g42.raw(dict({k:[b[0] for b in v] for k,v in B.items()},ms=[V.MS]*6,**{'Baseline v1':a}),'h02',h); T=Rr['ms'].mean(0); D=g42.dist(Rr,T); json.dump({k:[[p for i,p in enumerate(b[0]) if i in h] for b in v] for k,v in B.items()}|{'Baseline v1':[[p for i,p in enumerate(b) if i in h] for b in a]},open('/home/claude/gen2/work/h02.json','w')); json.dump(sorted(h),open('/home/claude/gen2/work/half0.json','w'))
    for k in list(B)+['Baseline v1']:
        bs=[b[0] for b in B[k]] if k in B else a; d=np.mean([V.dev(b)[1] for b in bs[:2]],0); g=Rr[k].mean(0)-T; print(f"{k:26s} 42: {D[k].mean():.2f} ({D[k].std(ddof=1):.2f})  16: {np.minimum(abs(d),10).mean():.2f}",'|',' '.join(f'{g42.K[j]}{g[j]:+.1f}' for j in np.argsort(-abs(g))[:6]))
    print(' / '.join(' '.join(l) for l in B['form + lone not after y'][0][0][sorted(h)[10]][:5]))
