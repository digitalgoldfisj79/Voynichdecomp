import sys; sys.path.insert(0,'/home/claude/fresh_20261223/scripts'); import t95_table as T, numpy as np
S=['herbalA','bathing','herbalB','stars','pharma']; m=lambda t,s:np.mean(T.D[t][s]); e=lambda t,s:np.std(T.D[t][s],ddof=1)
CAND=[f"medium{n}_h{h}t6_single_f{f}_w2" for n,h,f in [(a,5,f) for a in(78,104) for f in(0,1,3,4,5)]+[(78,4,0),(78,4,3),(78,4,5)]]+['T90 ours']; assert all(s in T.D[c] for c in CAND for s in S)
for h in S:
    c=min(CAND,key=lambda t:np.mean([m(t,s) for s in S if s!=h])); b=min(('T90 his','T90 refit'),key=lambda t:m(t,h)); d=m(b,h)-m(c,h); sd=np.hypot(e(c,h),e(b,h)); print(f"left out {h:8s} chosen on the rest: {c:32s} scores {m(c,h):.2f} ({e(c,h):.2f}) v {b} {m(b,h):.2f} ({e(b,h):.2f}): gap {d:+.2f}, SD {sd:.2f}, ratio {abs(d)/sd:.1f} {'AHEAD' if d>2*sd else 'BEHIND' if d<-2*sd else 'LEVEL'} | best possible there {min(m(t,h) for t in CAND):.2f} by {min(CAND,key=lambda t:m(t,h))}")
print('\nstars, written from recipe books'); [print(f"  {t:44s} {m(t,'stars'):.2f} ({e(t,'stars'):.2f})") for t in T.D if 'recipes' in t]
