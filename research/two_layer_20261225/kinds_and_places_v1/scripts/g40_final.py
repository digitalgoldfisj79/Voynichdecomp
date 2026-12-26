"""T144 final benchmark, run once after the freeze. Kinds and Places v1 against Baseline v1, three Naibbes, real vords by place, Quimpu (halves form). -> work/final.pkl, out/T144_*.csv"""
from g30_book import *; import g12_dev as V, g42, numpy as np, pickle, sys, time
from multiprocessing import Pool
N=int(sys.argv[1]) if len(sys.argv)>1 else 20; S_='/home/claude/sim/test/'
def quimpu(i):
    d=C(); L={}
    for h in('odd','even'):
        for p,li,ws in pickle.load(open(f'{F.B}work/t113/w_{h}_{i}.pkl','rb')): L.setdefault(p,[]).append((li,ws))
    out=[]
    for k,S in enumerate(F.SIDES):
        l=[w for _,w in sorted(L.get(kp.WD['sides'][k],[]),key=lambda x:x[0])]; l=l[:len(S['para'])]; out.append(l+[[] for _ in range(len(S['para'])-len(l))])
    return out
def job(x): nm,i,pk=x; return F.measure(V.cl(SETS[nm][i]),V.REF,PICK[pk])
if __name__=='__main__':
    t=time.time(); st=sources(); sh={s:Sheet(v) for s,v in st.items()}; bk=[book(st,sh,1000+i,check=(i==0)) for i in range(N)]; json.dump([b[0] for b in bk],open('/home/claude/gen2/work/kp_books.json','w')); print('step counts, sum of',N,'books',dict(sum((b[1] for b in bk),C())))
    a=json.load(open(F.B+'work/t134_books.json')); n_=json.load(open(S_+'t125_books.json')); M=min(N,10)
    SETS={'Kinds and Places':[b[0] for b in bk],'Baseline v1':a['S'][:N],'Naibbe published':n_['published'][:M],'Naibbe A recipe':n_['hisA'][:M],'Naibbe refitted':n_['refit'][:M],'real vords by place':a['byplace'][:M],'Quimpu':[quimpu(i+1) for i in range(M)]}
    five={k for k in range(len(F.SIDES)) if F.SIDES[k]['section'] in('Herbal A','Herbal B','Pharmaceutical','Stars','Baths') and any(SETS['Quimpu'][0][k])}
    PICK={'half 0':V.H[0],'half 1':V.H[1],'whole':set(range(len(F.SIDES))),'five sections':five}; print('sides for Quimpu',len(five),'vords there',sum(len(l) for k in five for l in V.MS[k]),{k:sum(len(l) for q in five for l in b[0][q]) for k,b in SETS.items()})
    res={}
    for pk in PICK:
        use=[k for k in SETS if (k!='Quimpu' or pk=='five sections')]; sets={k:(SETS[k] if pk in('whole','half 1') or k=='Quimpu' else SETS[k][:10]) for k in use}
        R=g42.raw(dict(ms=[V.MS]*10,**sets),'f_'+pk.replace(' ','_'),PICK[pk]); T=R['ms'].mean(0); D={k:v for k,v in g42.dist(R,T).items()}
        J=[(k,i,pk) for k in use for i in range(len(sets[k]))]
        with Pool(2) as p: r=p.map(job,J,chunksize=2)
        X={k:np.array([v for (q,_,_),v in zip(J,r) if q==k]) for k in use}; m=np.array(F.measure(V.MS,V.REF,PICK[pk])); res[pk]=dict(D=D,X=X,m=m,R=R)
        print(f'\n{pk}  [{time.time()-t:.0f}s]'); s16=np.array(json.load(open(F.B+'work/t136_manuscript.json'))['s'])*(1 if pk=='whole' else 2**.5)
        for k in use:
            w=F.compare(m,s16,X['Kinds and Places'],X[k]) if k!='Kinds and Places' else None; d=(X[k].mean(0)-m)/s16; g=(D[k].mean()-D['Kinds and Places'].mean()); sd=np.hypot(D[k].std(ddof=1),D['Kinds and Places'].std(ddof=1))
            print(f"{k:20s} 42: {D[k].mean():.2f} ({D[k].std(ddof=1):.2f})"+(f"  ours nearer by {g:+.2f}, SD {sd:.2f}, ratio {g/sd:+.1f}" if w else '')+f" | 16: {np.minimum(abs(d),10).mean():.2f}, within 2 units {int((abs(d)<=2).sum())}"+(f", ours wins {w[0]} losses {w[1]} {F.verdict(w[0],w[1])}" if w else ''))
    pickle.dump(res,open('/home/claude/gen2/work/final.pkl','wb')); print('done %.0fs'%(time.time()-t))
