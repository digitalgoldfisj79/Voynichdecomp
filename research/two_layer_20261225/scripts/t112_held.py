import sys,os; ARGV_=list(sys.argv); sec=ARGV_[1]; os.environ['SECN']=sec
B_='/home/claude/fresh_20261223/'; src=open(B_+'scripts/t112_gen7.py').read().split("\nif __name__")[0].replace("ARGV=list(sys.argv)","ARGV=['x','%s','x']"%sec); exec(src); exec(open(B_+'scripts/t112_naive.py').read())
N=Naive(C); WIN=ARGV_[2]; SEC_=ARGV_[3]; TAG=ARGV_[4]
def rd(p):
    L=[l.split() for l in open(p).read().split('\n')]; o=[];i=0
    for pg in C.PG: o.append(L[i:i+len(pg)]); i+=len(pg)
    return o
def texts(pt): return [rd(p) for p in sorted(glob.glob(BASE+pt))]
def make(a,tag,n):
    o=parse(a.split()); T=[]
    for i in range(n):
        W,st=build(o,777000+i); T.append(W); open(BASE+f'work/t112_txt/{sec}@{tag} - {i:02d}.txt','w').write('\n'.join(' '.join(w for w in l if WOK.fullmatch(w)) for pg in W for l in pg)+'\n')
    return T,tables(0,o)[-1],tables(1,o)[-1],st['note']/st['throws'],st['throws']/st['n']
A={}; T,c0,c1,nt,th=make(WIN,TAG+'win',10); A['NEW BUILD']=T; print(sec,'cells',c0,c1,'notes',round(nt,2),'throws a vord',round(th,2)); T2,c2,_,nt2,_=make(SEC_,TAG+'nv3',10); A['new, notes on half the throws (secondary)']=T2
old='work/t108_txt/%s@own - *.txt' if sec in('herbalB','stars','bathing') else 'work/t103_txt/%s@across_any1 - *.txt'
A['old best']=texts(old%sec); A['Naibbe, his tables']=texts('work/t90_txt/%s_his - *.txt'%sec); A['Naibbe, refitted']=texts('work/t90_txt/%s_refit - *.txt'%sec)
g=_r.Random(8); S_=[]
for _ in range(5): w=[x for pg in C.PG for l in pg for x in l]; g.shuffle(w); it=iter(w); S_.append([[[next(it) for _ in l] for l in pg] for pg in C.PG])
A['manuscript, vords shuffled']=S_; R={}
for k,T in A.items():
    if not T: continue
    Z=[C.z(W)[0] for W in T]; NZ=[N.z(W) for W in T]; a=[total(z) for z in Z]; b=[total(z) for z in NZ]; m={q:np.mean([z[q] for z in Z]) for q in Z[0]}; R[k]=dict(card=a,naive=b,z=m,nz={q:np.mean([z[q] for z in NZ]) for q in NZ[0]},within=sum(abs(v)<=2 for v in m.values()),dup=np.mean([len(set(w for pg in W for l in pg for w in l)) for W in T]))
    print(f"{sec:8s} {k:42s} n {len(T):2d} card {np.mean(a):.2f} ({np.std(a,ddof=1):.2f}) within2 {R[k]['within']:2d}/24 | naive {np.mean(b):.2f} ({np.std(b,ddof=1):.2f}) | different vords {R[k]['dup']:.0f} | worst",[(q,round(float(v),1)) for q,v in sorted(m.items(),key=lambda x:-abs(x[1]))[:6]],flush=True)
print(sec,'manuscript different vords',len(set(w for pg in C.PG for l in pg for w in l)))
pickle.dump(R,open(BASE+f'work/t112_{TAG}_{sec}.pkl','wb'))
