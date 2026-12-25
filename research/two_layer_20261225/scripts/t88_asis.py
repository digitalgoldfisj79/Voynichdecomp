"""T88 step 0 (description only): which vords behave as fixed words? For each common vord: how much of its sign's use is that one vord. args: B|A"""
import sys
PG=sys.argv[1]
exec(open('/home/claude/fresh_20261223/scripts/'+('t74_two_cols.py' if PG=='B' else 't82_a74.py')).read().split("os.makedirs(BASE + 'work/t74_txt'")[0])
W=[w for k in SK for h in (0,1) for _,ls in HK[k][h] for _,l in ls for w in l if OK.fullmatch(w)]; c=collections.Counter(W); N=len(W); S=collections.Counter(); FS=collections.Counter(); F=collections.defaultdict(collections.Counter)
for w,n in c.items():
    fr,sg=split(w)
    if sg: S[sg]+=n; F[sg][w]+=n; FS[fr]+=n
T=sum(S.values()); print(PG,'vords',N)
for w,n in c.most_common(30):
    fr,sg=split(w)
    if not sg: print(w,n,'no sign'); continue
    e=S[sg]*FS[fr]/T; print(f"{w:9s} {n:4d} {n/N:5.2%} | front {fr or '-':5s} sign {sg:6s} | {n/S[sg]:4.0%} of that sign | expected if front and sign were free {e:6.1f}, ratio {n/e:4.1f} | twice running {sum(a==b==w for k in SK for h in (0,1) for _,ls in HK[k][h] for _,l in ls for a,b in zip(l,l[1:]))} | others {[(a,b) for a,b in F[sg].most_common(5) if a!=w][:4]}")
