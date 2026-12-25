"""T91: plant names of the candidate chapters; and how the 'take' concept splits into nutzen and nehmen."""
import pickle, collections, importlib.util, re, gzip, json
B='/home/claude/fresh_20261223/'; s=importlib.util.spec_from_file_location('g',B+'scripts/t79_lists.py'); GT=importlib.util.module_from_spec(s); s.loader.exec_module(GT); T=GT.T
l1,l2,u2,fx,PL,CN=pickle.load(open(B+'work/t90_tables_herbalA.pkl','rb')); own=set(PL)
D=T.D['F205']; tk=[x for x in D['tokens']]; pos={}
for j,x in enumerate(tk): pos.setdefault(x[0],j)
ti=[tuple(pos[a] for a in (r.split('..')+[r])[:2]) for n,r in D['shift'] if n=='title']
for k,i,e in GT.FULL['gart']:
    f=[x for x in e if x in own]
    if 36<=len(f) and i in (13,69) or (len(f)>=36 and 'med/cold' in f[:36] and 'admin/take' in f[:36]):
        a,b=ti[i-1]; print(i,len(f),'| title:',' '.join(x[1] for x in tk[a:b+1])[:90],'| starts:',' '.join(x[1] for x in tk[b+1:b+14]),'| take',f[:36].count('admin/take'),'cold',f[:36].count('med/cold'),'different',len(set(f[:36])))
        if i==13: print('   ',[x.split('/')[1] for x in f[:36]])
tot=collections.Counter()
for k in ('F205','F167'):
    out,R,TT,L=T.tag(k); c=collections.Counter()
    for tid,g,i in out:
        if 'admin/take' in g: c['nutzen' if L[i]=='nutzen' or TT[i].startswith(('nu','genu')) else 'nehmen' if 'nehmen' in L[i] or re.match(r'(ge|in|ein)?n[ieo]m',TT[i]) else 'other '+TT[i]]+=1
    print(k,dict(c)); tot+=c
N=sum(CN.values()); print('pool',N,dict(tot),{a:f'{v/N:.1%}' for a,v in tot.items()},'| drink',CN['admin/drink'],f"{CN['admin/drink']/N:.1%}",'heat',CN['med/heat'])
out,R,TT,L=T.tag('F205'); j=[i for tid,g,i in out if 'admin/take' in g and L[i]=='nutzen'][:200:20]
for i in j: print('  ',' '.join(r[1] for r in R[max(0,i-6):i+5]))
sg=set(l1.values()); fr=set(v for r in l2.values() for v in r.values())|set(u2.values())
print('doubles that would misread',[(a,b,s_) for a in {v for r in l2.values() for v in r.values()} for b in fr if b for s_ in sg if T.G and False][:3])
