import os,sys; sec=sys.argv[1]; os.environ['SECN']=sec
exec(open('/home/claude/fresh_20261223/scripts/t112_lib.py').read()); C=card(sec); g=_r.Random(4)
def show(nm,Zs):
    k=list(Zs[0]); z={q:np.mean([x[q] for x in Zs]) for q in k}; t=[total(x) for x in Zs]; print(f"{sec:8s} {nm:26s} score {np.mean(t):.2f} (SD {np.std(t,ddof=1) if len(t)>1 else 0:.2f}) within 2: {sum(abs(v)<=2 for v in z.values())}/24 | worst",sorted([(q,round(float(v),1)) for q,v in z.items()],key=lambda x:-abs(x[1]))[:7],flush=True); return z
def rd(p):
    L=[l.split() for l in open(p).read().split('\n')]; o=[];i=0
    for pg in C.PG: o.append(L[i:i+len(pg)]); i+=len(pg)
    return o
# half the manuscript in place of the whole: folio sides of one half written over the other's layout
Z=[]
for r in range(4):
    fo=sorted({FOL(f) for f in C.names}); g.shuffle(fo); A=set(fo[::2]); L=C.L; ii=[i for i,f in enumerate(C.names) if FOL(f) in A]; c=Card.__new__(Card); c.names=[C.names[i] for i in ii]; c.paras=[C.paras[i] for i in ii]; jj=[i for i in range(len(L)) if i not in ii]; c.m=raw([C.names[i] for i in jj],[C.PG[i] for i in jj],[C.paras[i] for i in jj]); c.u={k:v*(2 if 'used' in k else math.sqrt(2)) for k,v in C.u.items()}; Z.append(c.z([C.PG[i] for i in ii])[0])
show('half against half',Z)
Z=[]
for r in range(3): w=[x for pg in C.PG for l in pg for x in l]; g.shuffle(w); it=iter(w); Z.append(C.z([[[next(it) for _ in l] for l in pg] for pg in C.PG])[0])
show('vords shuffled',Z)
for nm,pt in(('Naibbe, his','work/t90_txt/%s_his - *.txt'),('Naibbe, refitted','work/t90_txt/%s_refit - *.txt'),('old best (own table)','work/t108_txt/%s@own - *.txt' if sec in('herbalB','stars','bathing') else 'work/t103_txt/%s@across_any1 - *.txt')):
    F=sorted(glob.glob(BASE+pt%sec))[:5]
    if F: show(nm,[C.z(rd(p))[0] for p in F])
