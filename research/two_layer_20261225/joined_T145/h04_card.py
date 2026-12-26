from h02_try import *; import kp3
def book3(st,sh,card,seed,pick=None):
    R=random.Random(seed); ct=C(); at={}; pages=[]
    for i,S in enumerate(F.SIDES):
        s=SEC[i]
        if pick is not None and i not in pick: pages.append([[] for _ in S['para']]); continue
        v=st[s]; at.setdefault(s,R.randrange(len(v)))
        def feed():
            while True: x=v[at[s]%len(v)]; at[s]+=1; yield x
        pages.append(kp3.write_side3(feed(),sh[s],card[s] if isinstance(card,dict) else card,S['para'],kp.WD['free'][i],ct))
    return pages,ct
LA=dict(A=('Herbal A','Pharmaceutical'),B=('Herbal B','Baths','Stars','Rosettes'))
if __name__=='__main__':
    st=sources(); sh={s:kp3.number(Sheet(v)) for s,v in st.items()}; h=V.H[0]; O={'all':kp3.orders(h),'A':kp3.orders(h,secs=LA['A']),'B':kp3.orders(h,secs=LA['B'])}
    c1={n:kp3.Card(sh,st,*O['all'],n) for n in(25,32,40,50)}; two={s:(lambda k:kp3.Card(sh,st,*O[k],40))(LANG[s]) for s in sh}
    print('rows',len(c1[40].rows),[('/'.join(m),{p:c1[40].R[p][i] for p in 'PLyno'}) for i,m in enumerate(c1[40].rows[:14])]); print({k:v for k,v in c1[40].E.items()})
    A={'joined, first form':lambda i:book2(st,sh,60+i,dict(lone=1),pick=h)}|{f'one card, {n} rows':(lambda n:lambda i:book3(st,sh,c1[n],60+i,h))(n) for n in c1}|{'two cards, 40 rows':lambda i:book3(st,sh,two,60+i,h)}
    B={k:[f(i) for i in range(3)] for k,f in A.items()}; a=json.load(open(F.B+'work/t134_books.json'))['S'][:3]; Rr=g42.raw(dict({k:[b[0] for b in v] for k,v in B.items()},ms=[V.MS]*6,**{'Baseline v1':a}),'h04',h); T=Rr['ms'].mean(0); D=g42.dist(Rr,T); json.dump({k:[[p for i,p in enumerate(b[0]) if i in h] for b in v] for k,v in B.items()},open('/home/claude/gen2/work/h04.json','w'))
    for k in list(B)+['Baseline v1']:
        bs=[b[0] for b in B[k]] if k in B else a; d=np.mean([V.dev(b)[1] for b in bs[:2]],0); g=Rr[k].mean(0)-T; p=V.plain(bs[0]); print(f"{k:22s} 42: {D[k].mean():.2f} ({D[k].std(ddof=1):.2f})  16: {np.minimum(abs(d),10).mean():.2f} types {p['types']} once {p['once']} len {p['length']}",'|',' '.join(f'{g42.K[j]}{g[j]:+.1f}' for j in np.argsort(-abs(g))[:6]),dict(B[k][0][1]) if k=='one card, 40 rows' else '')
    print(' / '.join(' '.join(l) for l in B['one card, 40 rows'][0][0][sorted(h)[10]][:5]))
