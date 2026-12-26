"""T147 design step: six versions, half 0, one round"""
from h02_try import *; import kp7, pickle
LA=dict(A=('Herbal A','Pharmaceutical'),B=('Herbal B','Baths','Stars','Rosettes'))
def book7(st,Y,seed,pick=None):
    R=random.Random(seed); ct=C(); at={}; pages=[]; bad=0; n=0
    for i,S in enumerate(F.SIDES):
        s=SEC[i]; Z=Y[s] if isinstance(Y,dict) else Y
        if pick is not None and i not in pick: pages.append([[] for _ in S['para']]); continue
        v=st[s]; at.setdefault(s,R.randrange(len(v)))
        def feed():
            while True: x=v[at[s]%len(v)]; at[s]+=1; yield x
        k=[]; o=kp7.write7(feed(),s,Z,S['para'],kp.WD['free'][i],ct,k); r=kp7.read7(o,Z,S['para']); n+=len(k); bad+=sum(a!=b for a,b in zip(k,r))+abs(len(k)-len(r)); pages.append(o)
    ct['read']=n; ct['wrong']=bad; return pages,ct
if __name__=='__main__':
    st=sources(); h=V.H[0]; mk=lambda **k:kp7.Joined(st,h,**k)
    Ys={'no blocks (control)':mk(blocks=1),'four blocks':mk(),'two blocks':mk(blocks=2),'four blocks, 26 rows':mk(rows=26),'four blocks, 54 words':mk(places=54)}
    t={k:kp7.Joined(st,h,secs=LA.get(k)) for k in('A','B','all')}; Ys['four blocks, cards A and B']={s:t[LANG[s]] for s in st}
    B={k:[book7(st,Y,60+i,h) for i in range(5)] for k,Y in Ys.items()}; a=json.load(open(F.B+'work/t134_books.json'))['S'][:5]; kk=[book(st,{s:Sheet(v) for s,v in st.items()},60+i,pick=h) for i in range(5)]
    Rr=g42.raw(dict({k:[b[0] for b in v] for k,v in B.items()},ms=[V.MS]*6,**{'Baseline v1':a,'Kinds and Places v1':[b[0] for b in kk]}),'i01',h); T=Rr['ms'].mean(0); D=g42.dist(Rr,T); json.dump({k:[[p for i,p in enumerate(b[0]) if i in h] for b in v] for k,v in B.items()}|{'K&P':[[p for i,p in enumerate(b[0]) if i in h] for b in kk],'v1':[[p for i,p in enumerate(b) if i in h] for b in a]},open('/home/claude/gen2/work/i01.json','w')); pickle.dump(Ys,open('/home/claude/gen2/work/i01.pkl','wb'))
    for k in list(B)+['Kinds and Places v1','Baseline v1']:
        bs=[b[0] for b in B[k]] if k in B else a if k[0]=='B' else [b[0] for b in kk]; g=Rr[k].mean(0)-T; p=V.plain(bs[0]); Y=Ys.get(k); cells=(sum(z.cells for z in {id(q):q for q in Y.values()}.values()) if isinstance(Y,dict) else Y.cells) if Y else '-'
        print(f"{k:28s} 42: {D[k].mean():.2f} ({D[k].std(ddof=1):.2f}) cells {cells} types {p['types']} once {p['once']} len {p['length']} Hf {p['Hfront']} He {p['Hend']}",'|',' '.join(f'{g42.K[j]}{g[j]:+.1f}' for j in np.argsort(-abs(g))[:5]),'| wrong',sum(b[1]['wrong'] for b in B[k]) if k in B else '-','of',sum(b[1]['read'] for b in B[k]) if k in B else '-','lost',round(B[k][0][1]['small word lost']/B[k][0][1]['vords'],3) if k in B else '-')
    Y=Ys['four blocks']; print(len(Y.E),Y.E); print({k:list(v.values())[:6] for k,v in Y.R.items() if k[0] in 'yn'}); print(' / '.join(' '.join(l) for l in B['four blocks'][0][0][sorted(h)[10]][:5]))
