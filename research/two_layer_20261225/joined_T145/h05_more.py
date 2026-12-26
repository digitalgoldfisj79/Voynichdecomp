from h02_try import *; import kp4
def book4(st,Y,seed,pick=None):
    R=random.Random(seed); ct=C(); at={}; pages=[]
    for i,S in enumerate(F.SIDES):
        s=SEC[i]
        if pick is not None and i not in pick: pages.append([[] for _ in S['para']]); continue
        v=st[s]; at.setdefault(s,R.randrange(len(v)))
        def feed():
            while True: x=v[at[s]%len(v)]; at[s]+=1; yield x
        pages.append(kp4.write4(feed(),s,Y[s] if isinstance(Y,dict) else Y,S['para'],kp.WD['free'][i],ct))
    return pages,ct
LA=dict(A=('Herbal A','Pharmaceutical'),B=('Herbal B','Baths','Stars','Rosettes'))
if __name__=='__main__':
    st=sources(); h=V.H[0]; mk=lambda **k:kp4.Sys(st,h,**k)
    Ys={'36 rows, 18 endings':mk(rows=36,ne=18,places=18),'36 rows, 36 endings':mk(rows=36,ne=36,places=36),'36 rows, 54 endings':mk(rows=36,ne=54,places=54),'50 rows, 54 endings':mk(rows=50,ne=54,places=54),'28 rows, 54 endings':mk(rows=28,ne=54,places=54)}
    t={k:kp4.Sys(st,h,rows=36,ne=54,places=54,secs=LA.get(k)) for k in('A','B','all')}; Ys['two cards, 36 rows, 54']={s:t[LANG[s]] for s in st}
    B={k:[book4(st,Y,60+i,h) for i in range(3)] for k,Y in Ys.items()}; a=json.load(open(F.B+'work/t134_books.json'))['S'][:3]; Rr=g42.raw(dict({k:[b[0] for b in v] for k,v in B.items()},ms=[V.MS]*6,**{'Baseline v1':a}),'h05',h); T=Rr['ms'].mean(0); D=g42.dist(Rr,T); json.dump({k:[[p for i,p in enumerate(b[0]) if i in h] for b in v] for k,v in B.items()},open('/home/claude/gen2/work/h05.json','w'))
    for k in list(B)+['Baseline v1']:
        bs=[b[0] for b in B[k]] if k in B else a; d=np.mean([V.dev(b)[1] for b in bs[:2]],0); g=Rr[k].mean(0)-T; p=V.plain(bs[0]); print(f"{k:24s} 42: {D[k].mean():.2f} ({D[k].std(ddof=1):.2f})  16: {np.minimum(abs(d),10).mean():.2f} types {p['types']} once {p['once']} len {p['length']} He {p['Hend']}",'|',' '.join(f'{g42.K[j]}{g[j]:+.1f}' for j in np.argsort(-abs(g))[:6]),dict(B[k][0][1]) if k=='36 rows, 54 endings' else '')
    Y=Ys['36 rows, 54 endings']; print(len(Y.rh),list(Y.rh)[:12],{k:len(v) for k,v in Y.E.items()}); print(' / '.join(' '.join(l) for l in B['36 rows, 54 endings'][0][0][sorted(h)[10]][:5]))
