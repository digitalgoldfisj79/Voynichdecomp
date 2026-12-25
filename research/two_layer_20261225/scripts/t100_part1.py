import sys,re,collections,pickle,random,csv,itertools,numpy as np
B='/home/claude/fresh_20261223/'; sys.path.insert(0,B+'scripts'); import t52_zl3b as Z, t95_slots as SL; PG=Z.parse(); import os,io,contextlib
os.environ['SECN']='herbalA'
with contextlib.redirect_stdout(io.StringIO()): exec(open(B+'scripts/t90_a74.py').read().split("os.makedirs(BASE + 'work/t74_txt'")[0])
B='/home/claude/fresh_20261223/'; PG=_PG; R=np.random.default_rng(100); S={'herbalA':('H','A'),'pharma':('P','A'),'herbalB':('H','B'),'bathing':('B','B'),'stars':('S','B'),'textB':('T','B')}
def vords(i,l): return [[x for q in lo['segs'] for w in q for x in w.split(',') if re.fullmatch('[a-wyz]+',x) and split(x)[1]] for p in PG.values() if p['I']==i and p['L']==l for lo in p['loci'] if lo['type']=='P']
V={s:[w for l in vords(*d) for w in l] for s,d in S.items()}; E={s:[split(w)[1] for w in v] for s,v in V.items()}; F={s:[split(w)[0] or '-' for w in v] for s,v in V.items()}
X=pickle.load(open(B+'work/t92_counts.pkl','rb')); G={k:[SL.MED[l] for l,p,_ in o if p in('noun','verb','adj') and l in SL.MED] for k,o in X.items()}
P=collections.Counter(); [P.update({w:n/len(G[k]) for w,n in collections.Counter(G[k]).items()}) for k in('GART 1487 full','Herbal 1511')]; T78={w for w,_ in P.most_common(78)}; G78={k:[w for w in v if w in T78] for k,v in G.items()}
def js(a,b):
    a,b=collections.Counter(a),collections.Counter(b); n,m=sum(a.values()),sum(b.values()); d=0
    for k in set(a)|set(b):
        p,q=a[k]/n,b[k]/m; r=(p+q)/2; d+=(p*np.log2(p/r) if p else 0)/2+(q*np.log2(q/r) if q else 0)/2
    return d
def dist(a,b,n):
    a,b=np.array(a),np.array(b); o=[];f=[]
    for _ in range(30):
        x,y=R.permutation(a),R.permutation(b); h=min(n,len(a)//2,len(b)//2); o.append(js(x[:h],y[:h])); f.append((js(x[:h],x[h:2*h])+js(y[:h],y[h:2*h]))/2)
    return np.mean(o)-np.mean(f),np.std(np.array(o)-np.array(f),ddof=1),h
rows=[]; print('vords',{s:len(v) for s,v in V.items()},'german',{k:len(v) for k,v in G78.items()})
def halves(D,nm):      # different leaves of the same section: the honest floor
    pass
for nm,D in(('endings',E),('fronts',F)):
    print('\nMANUSCRIPT',nm)
    for a,b in itertools.combinations(D,2): d,s,h=dist(D[a],D[b],2000); same=S[a][1]==S[b][1]; rows.append([nm,a,b,'same language' if same else 'A v B',h,round(d,4),round(s,4)]); print(f"  {a:8s} {b:8s} {'same' if same else 'A v B'} {d:.3f} (SD {s:.3f}, n {h})")
    for s_,(i,l) in S.items():      # folio halves
        fo=collections.defaultdict(list); [fo[re.match(r'f\d+',f).group(0) if re.match(r'f\d',f) else f].extend((split(x)[1] if nm=='endings' else split(x)[0] or '-') for lo in p['loci'] if lo['type']=='P' for q in lo['segs'] for w in q for x in w.split(',') if re.fullmatch('[a-wyz]+',x) and split(x)[1]) for f,p in PG.items() if p['I']==i and p['L']==l]
        z=[]; ks=list(fo)
        for _ in range(10): k=R.permutation(len(ks)); A=[w for t in k[::2] for w in fo[ks[t]]]; C=[w for t in k[1::2] for w in fo[ks[t]]]; z.append(dist(A,C,2000)[0])
        rows.append([nm,s_,s_,'two halves, different folios','',round(np.mean(z),4),round(np.std(z,ddof=1),4)]); print(f"  {s_:8s} against itself, folios split in two: {np.mean(z):.3f} (SD {np.std(z,ddof=1):.3f})")
print('\nGERMAN, 78 properties'); K=['GART 1487 full','Gart 1485 sample','Herbal 1511','Ortolf','Admont','Breslau','Ulm wounds','Pfalzpaint','Surgery 1497','Health 1443','Nature c1350']; Q=[]
for a,b in itertools.combinations(K,2): d,s,h=dist(G78[a],G78[b],2000); herb={'GART 1487 full','Gart 1485 sample','Herbal 1511'}; t='herbal v herbal' if {a,b}<=herb else 'different subject'; Q.append((d,a,b,t,h)); rows.append(['German',a,b,t,h,round(d,4),round(s,4)])
for q in sorted(Q): print(f"  {q[0]:.3f} {q[1]} | {q[2]} | {q[3]} (n {q[4]})")
csv.writer(open(B+'T100_distances.csv','w')).writerows([['what','one','other','kind','vords each side','distance (bits, floor taken off)','SD']]+rows)
