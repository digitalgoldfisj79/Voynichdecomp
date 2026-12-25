exec(open('/home/claude/fresh_20261223/scripts/t109_units.py').read().split("if __name__")[0]); import itertools
C=pickle.load(open(B+'work/t109_curves.pkl','rb')); U=list(dict.fromkeys(a for a,_ in C)); L=400
pad=lambda c: np.pad(c,(0,max(0,1500-len(c))))[:1500]
bk=sorted({k for _,k in C if k.startswith('F')}); r=random.Random(1090); r.shuffle(bk); DEV=set(bk[::2]); med=['Ortolf','Admont','Breslau','Health 1443','GART 1487 full','Gart 1485 sample','Ulm wounds','Pfalzpaint']; DEV|={'Ortolf','Breslau','GART 1487 full','Ulm wounds'}
def ref(fam,books): return np.mean([np.mean([pad(c) for u in fam for c in C.get((u,k),[])],0) for k in books if any((u,k) in C for u in fam)],0)
def near(c,R): d={f:tv(c,m) for f,m in R.items()}; f=min(d,key=d.get); return f,d
def test(FAM,books,loo=False):
    R={f:ref(us,DEV) for f,us in FAM.items()}; J=collections.defaultdict(collections.Counter)
    for f,us in FAM.items():
        for u in us:
            for k in books:
                for c in C.get((u,k),[])[:1]: J[u][near(c,R)[0]]+=1
    return R,J
F0={u:[u] for u in U}; R,J=test(F0,DEV)
print('development books, each unit on its own: share right'); 
for u in U: print(f'  {u:28s}',{a:n for a,n in J[u].most_common(4)})
pickle.dump((DEV,U),open(B+'work/t109_split.pkl','wb')); print('between family means:'); 
for a,b in itertools.combinations(U,2):
    d=tv(R[a],R[b]); 
    if d<.12: print('  ',a,'/',b,round(d,3))
