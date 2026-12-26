"""T147: the unseen half, one run. Reads only the frozen cards."""
from i01_design import *; import hashlib, collections
h1=V.H[1]; st=sources(); O='/home/claude/gen2/out/'; WK='/home/claude/gen2/work/'
FZ={l.split()[0]:l.split()[1] for l in open(WK+'FROZEN_joined_v1.txt') if l.startswith('joined')}
def load(nm):
    s=open(O+nm+'.json').read(); assert hashlib.sha256(s.encode()).hexdigest()==FZ[nm]; d=json.loads(s); Y=object.__new__(kp7.Joined); Y.blocks=d['blocks']; Y.E=d['endings']; Y.rows=[tuple(m) for m in d['rows']]; Y.ix={m:i for i,m in enumerate(Y.rows)}; Y.rh={r:i for i,r in enumerate(d['rhymes'])}; Y.W=d['words']; Y.P={k:{(m,w):i for m in v for i,w in enumerate(v[m])} for k,v in Y.W.items()}; Y.R={tuple(k.split('|')):{tuple(json.loads(m)):f for m,f in v.items()} for k,v in d['card'].items()}; return Y
def shuffled(Y,seed):
    Z=object.__new__(kp7.Joined); Z.__dict__.update(Y.__dict__); r=random.Random(seed); Z.R={}
    for k,v in Y.R.items(): f=list(v.values()); r.shuffle(f); Z.R[k]=dict(zip(v,f))
    return Z
A,Pn=load('joined_card_v1'),load('joined_card_v1_plain'); N=10
def whole(seed):
    """whole real vords by section and place, counted on half 0 only"""
    c=collections.defaultdict(C); R=random.Random(seed); pages=[]
    for i in V.H[0]:
        for y,l in enumerate(V.MS[i]):
            for j,w in enumerate(l): p=kp7.place(l[j-1] if j else '',j==0,F.SIDES[i]['para'][y]); c[SEC[i],p][w]+=1
    for i,S in enumerate(F.SIDES):
        s=SEC[i]
        if i not in h1: pages.append([[] for _ in S['para']]); continue
        out=[]
        for y,pa in enumerate(S['para']):
            o=[]; x=0.
            while True:
                q=c[s,kp7.place(o[-1] if o else '',not o,pa)] or c[s,'o']; t=R.choices(list(q),weights=list(q.values()))[0]; w=kp7.wd(t)+(kp7.SP if o else 0)
                if x+w>kp.WD['free'][i][y] and o: break
                o.append(t); x+=w
            out.append(o)
        pages.append(out)
    return pages
if __name__=='__main__':
    one={s:Sheet(v) for s,v in st.items()}; a=json.load(open(F.B+'work/t134_books.json'))['S'][:N]
    B={'joined card':[book7(st,A,700+i,h1) for i in range(N)],'joined card, plain':[book7(st,Pn,700+i,h1) for i in range(N)],'card dealt at random':[book7(st,shuffled(A,i),700+i,h1) for i in range(N)]}; ct={k:[b[1] for b in v] for k,v in B.items()}; B={k:[b[0] for b in v] for k,v in B.items()}
    B['Kinds and Places v1']=[book(st,one,700+i,pick=h1)[0] for i in range(N)]; B['Baseline v1']=a; B['whole vords by place']=[whole(900+i) for i in range(N)]
    Rr=g42.raw(dict(B,ms=[V.MS]*N),'i03',h1); T=Rr['ms'].mean(0); D=g42.dist(Rr,T); json.dump({k:[[p for i,p in enumerate(b) if i in h1] for b in v] for k,v in B.items()},open(WK+'i03.json','w')); json.dump(sorted(h1),open(WK+'half1.json','w')); pickle.dump(dict(D={k:v.tolist() for k,v in D.items()},R={k:v.tolist() for k,v in Rr.items()},K=g42.K,ct=[{k:dict(c) for k,c in zip(ct,x)} for x in zip(*ct.values())]),open(WK+'i03.pkl','wb'))
    for k in B:
        g=Rr[k].mean(0)-T; p=V.plain(B[k][0],1); d=np.mean([V.dev(b,1)[1] for b in B[k][:4]],0); print(f"{k:24s} 42: {D[k].mean():.2f} ({D[k].std(ddof=1):.2f})  16: {np.minimum(abs(d),10).mean():.2f} types {p['types']} once {p['once']} len {p['length']} Hf {p['Hfront']} He {p['Hend']}",'|',' '.join(f'{g42.K[j]}{g[j]:+.1f}' for j in np.argsort(-abs(g))[:6]),'| wrong',sum(c['wrong'] for c in ct[k]) if k in ct else '-','of',sum(c['read'] for c in ct[k]) if k in ct else '-')
    print('ms',V.plain(V.MS,1),'ms v itself',D['ms'].mean())
