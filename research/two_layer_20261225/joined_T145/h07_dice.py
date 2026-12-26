from h02_try import *; import kp5
def book5(st,Y,seed,pick=None):
    R=random.Random(seed); ct=C(); at={}; pages=[]
    for i,S in enumerate(F.SIDES):
        s=SEC[i]
        if pick is not None and i not in pick: pages.append([[] for _ in S['para']]); continue
        v=st[s]; at.setdefault(s,R.randrange(len(v)))
        def feed():
            while True: x=v[at[s]%len(v)]; at[s]+=1; yield x
        pages.append(kp5.write5(feed(),s,Y[s] if isinstance(Y,dict) else Y,S['para'],kp.WD['free'][i],ct,R))
    return pages,ct
LA=dict(A=('Herbal A','Pharmaceutical'),B=('Herbal B','Baths','Stars','Rosettes'))
def panel5(tag,Ys,nb=3,extra=None,h=0):
    st=sources(); P=V.H[h]; B={k:[book5(st,Y,60+i,P) for i in range(nb)] for k,Y in Ys.items()}; a=json.load(open(F.B+'work/t134_books.json'))['S'][:3]; Rr=g42.raw(dict({k:[b[0] for b in v] for k,v in B.items()},ms=[V.MS]*6,**{'Baseline v1':a}),tag,P); T=Rr['ms'].mean(0); D=g42.dist(Rr,T); json.dump({k:[[p for i,p in enumerate(b[0]) if i in P] for b in v] for k,v in B.items()},open(f'/home/claude/gen2/work/{tag}.json','w'))
    for k in list(B)+['Baseline v1']:
        bs=[b[0] for b in B[k]] if k in B else a; d=np.mean([V.dev(b,h)[1] for b in bs[:2]],0); g=Rr[k].mean(0)-T; p=V.plain(bs[0],h); print(f"{k:26s} 42: {D[k].mean():.2f} ({D[k].std(ddof=1):.2f})  16: {np.minimum(abs(d),10).mean():.2f} types {p['types']} once {p['once']} len {p['length']} Hf {p['Hfront']} He {p['Hend']}",'|',' '.join(f'{g42.K[j]}{g[j]:+.1f}' for j in np.argsort(-abs(g))[:5]))
    return B
if __name__=='__main__':
    st=sources(); h=V.H[0]; t={k:kp5.Dice(st,h,secs=LA.get(k),cells=0) for k in('A','B','all')}; t6={k:kp5.Dice(st,h,secs=LA.get(k),cells=6) for k in('A','B','all')}
    B=panel5('h07',{'ceiling, one card':t['all'],'ceiling, cards A and B':{s:t[LANG[s]] for s in st},'six cells, one card':t6['all'],'six cells, cards A and B':{s:t6[LANG[s]] for s in st},'six cells, 28 rows, A B':{s:kp5.Dice(st,h,secs=LA.get(LANG[s]),cells=6,rows=28) for s in ('herbalA','herbalB','astro')} and {s:q for s in st for q in [{'A':0}] and [kp5.Dice(st,h,secs=LA.get(LANG[s]),cells=6,rows=28)]}})
    print(' / '.join(' '.join(l) for l in B['six cells, cards A and B'][0][0][sorted(h)[10]][:5]))
