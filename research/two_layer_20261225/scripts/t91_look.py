"""T91 step 0: the frozen herbal A tables, German headwords for the 104 items, and candidate passages."""
import pickle, collections, importlib.util, sys
B='/home/claude/fresh_20261223/'; s=importlib.util.spec_from_file_location('g',B+'scripts/t79_lists.py'); GT=importlib.util.module_from_spec(s); s.loader.exec_module(GT); T=GT.T
l1,l2,u2,fx,PL,CN=pickle.load(open(B+'work/t90_tables_herbalA.pkl','rb')); N=sum(CN.values())
LM=collections.defaultdict(collections.Counter)
for k in ('F205','F167'):
    out,R,TT,L=T.tag(k)
    for tid,g,i in out:
        for x in g: LM[x][L[i] or '~'+R[i][1]]+=1
print('whole',fx,'| signs',len(l1),'| usual',len(u2),'| fronts',sorted({v for r in l2.values() for v in r.values()}))
for i,q in enumerate(PL): print(i+1,q,CN[q],fx.get(q) or l1.get(q),'|',u2.get((l1.get(q),True),''),u2.get((l1.get(q),False),''),'|',LM[q].most_common(3))
own=set(PL); C=[]
for bk in ('gart','herbal1511'):
    for a,b,e in GT.FULL[bk]:
        f=[x for x in e if x in own]
        if 36<=len(f)<=75: C.append((len(set(f[:36])),len(f),bk,b,f[:36]))
for c in sorted(C,key=lambda c:-c[0])[:8]: print(c[:4],'take' ,c[4].count('admin/take'),'cold',c[4].count('med/cold'),[x.split('/')[1] for x in c[4]])
