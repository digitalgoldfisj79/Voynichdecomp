"""T116: find stretches of the period books that carry many words of a section's own list. python3 t116_find.py SEC BOOK GROUP [need words regex]"""
import json,pickle,sys,re
B='/home/claude/fresh_20261223/work/'; sec,book,g=sys.argv[1:4]; need=re.compile(sys.argv[4]) if len(sys.argv)>4 else None; T=json.load(open(B+f't116_{sec}.json')); W=set(T['words'][g][:len(T['strip'])]); G=pickle.load(open(B+'t105_counts.pkl','rb'))[book]; L=int(sys.argv[5]) if len(sys.argv)>5 else 40
C=[]
for i in range(6,len(G)-L-10):
    s=G[i:i+L]; con=[l for l,p,_ in s if p in('noun','verb','adj')]; h=[l for l in con if l in W]; bad=sum(p in('?','latin') or l.startswith('~') for l,p,_ in s)
    if need and not any(need.search(l) for l,_,_ in s): continue
    C.append((len(set(h))-.7*bad-.3*(len(con)-len(h)),i,len(h),len(con),bad))
C.sort(reverse=True); last=[]
for sc,i,h,n,b in C:
    if all(abs(i-j)>50 for j in last):
        last.append(i); print(f'[{i}] {h}/{n} on list, {b} unknown:',' '.join(x for _,_,x in G[i-8:i+L+10])); print('     ',[l for l,p,_ in G[i:i+L] if l in W and p in('noun','verb','adj')])
    if len(last)>=6: break
