import csv, collections, pickle, numpy as np
B='/home/claude/fresh_20261223/'; G=B+'ext_naibbe/repo/figure_utils/gaskell_bowern_2022/'; rd=lambda p:{r['text']:r for r in csv.DictReader(open(p,encoding='utf-8',errors='replace'))}
enc=rd(G+'results/metrics_enciphered.csv'); K=[k for k in next(iter(enc.values())) if k!='text']; v=lambda r:np.array([float(r[k]) for k in K]); sd=np.array([v(r) for r in enc.values()]).std(0,ddof=1)
new={**rd(B+'work/t88_42/r0/metrics.csv'),**rd(B+'work/t88_42/r1/metrics.csv')}; g=collections.defaultdict(list); [g[t.split(' - ')[0]].append(v(r)/sd) for t,r in new.items()]
M=g['manuscriptA'][0]; ms=pickle.load(open(B+'work/t88_msA.pkl','rb')); A=list('abcd'); R={a:pickle.load(open(B+f'work/t88_{a}.pkl','rb')) for a in A}; D={a:[float(np.sqrt(((x-M)**2).sum())) for x in g[a]] for a in A}
rows=['42','commonest vord','70 commonest vords','different per 1,000','different vords in all','types seen once','same vord twice running','conditional entropy','place in line, first glyph','last glyph to next first','paragraph opens with tall sign','long-range slope','page drift','read back','cells','item share','thrown again','fixed share']
f=lambda a,r:(np.mean(D[a]),np.std(D[a],ddof=1)) if r=='42' else (np.mean([x[r] for x in R[a]]),np.std([x[r] for x in R[a]],ddof=1))
w=csv.writer(open(B+'T88_results_table.csv','w')); w.writerow(['measure','manuscript']+[y for a in A for y in (a,'SD')])
for r in rows:
    m=0 if r=='42' else ms.get(r,''); w.writerow(['42 measures' if r=='42' else r,m]+[round(float(y),4) for a in A for y in f(a,r)]); print(f"{r:32s} ms {m if m=='' else round(float(m),4)} | "+' | '.join(f"{a} {f(a,r)[0]:.4g} ({f(a,r)[1]:.2g})" for a in A))
print({a:len(D[a]) for a in A})

def cmp(a,q,r):
    x,y=f(a,r),f(q,r); s=(x[1]**2+y[1]**2)**.5; return x[0]-y[0],s,abs(x[0]-y[0])/s if s else 0
for a,q in (('b','a'),('c','a'),('d','a'),('d','b'),('c','b'),('d','c')):
    d,s,z=cmp(a,q,'42'); print(f"{a} v {q}: 42 gap {d:+.2f}, combined SD {s:.2f}, ratio {z:.1f} | first glyph by place gap to ms {abs(f(q,rows[8])[0]-ms[rows[8]]):.3f} -> {abs(f(a,rows[8])[0]-ms[rows[8]]):.3f} ratio {cmp(a,q,rows[8])[2]:.1f} | join kept {f(a,rows[9])[0]/f(q,rows[9])[0]:.0%} tall {f(a,rows[10])[0]:.2f} commonest off {abs(f(a,'commonest vord')[0]-ms['commonest vord'])*100:.2f} v {abs(f(q,'commonest vord')[0]-ms['commonest vord'])*100:.2f}")
import re
for a in A:
    T=[open(B+f'work/t88_txt/{a} - {i:02d}.txt').read().split() for i in range(10)]; m0=open(B+'work/t88_txt/manuscriptA - 00.txt').read().split() if a=='a' else None
    if m0: MS=collections.Counter(m0); n0=len(m0); print('vord shares, manuscript', {w:round(MS[w]/n0*100,2) for w in ('daiin','s','dain','sho','chol','chor','okaiin','aiin','r')})
    print(a,{w:round(np.mean([x.count(w)/len(x) for x in T])*100,2) for w in ('daiin','s','dain','sho','chol','chor','okaiin','aiin','r')})
