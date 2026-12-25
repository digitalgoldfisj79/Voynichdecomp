import csv, collections, pickle, numpy as np
B='/home/claude/fresh_20261223/'; G=B+'ext_naibbe/repo/figure_utils/gaskell_bowern_2022/'; rd=lambda p:{r['text']:r for r in csv.DictReader(open(p,encoding='utf-8',errors='replace'))}
enc=rd(G+'results/metrics_enciphered.csv'); K=[k for k in next(iter(enc.values())) if k!='text']; v=lambda r:np.array([float(r[k]) for k in K]); sd=np.array([v(r) for r in enc.values()]).std(0,ddof=1)
new={**rd(B+'work/t87_42/r0/metrics.csv'),**rd(B+'work/t87_42/r1/metrics.csv')}; g=collections.defaultdict(list); [g[t.split(' - ')[0]].append(v(r)/sd) for t,r in new.items()]
M=g['manuscriptA'][0]; ms=pickle.load(open(B+'work/t87_msA.pkl','rb')); A='latin_full_leaf latin_cut_leaf gart_take gart_none h1511_take h1511_drink'.split(); R={a:pickle.load(open(B+f'work/t87_{a}.pkl','rb')) for a in A}; D={a:[float(np.sqrt(((x-M)**2).sum())) for x in g[a]] for a in A}
rows=['42','commonest vord','70 commonest vords','different per 1,000','different vords in all','types seen once','same vord twice running','conditional entropy','place in line, first glyph','last glyph to next first','paragraph opens with tall sign','long-range slope','page drift','read back','cells','item share']
f=lambda a,r:(np.mean(D[a]),np.std(D[a],ddof=1)) if r=='42' else (np.mean([x[r] for x in R[a]]),np.std([x[r] for x in R[a]],ddof=1))
w=csv.writer(open(B+'T87_results_table.csv','w')); w.writerow(['measure','manuscript']+[y for a in A for y in (a,'SD')])
for r in rows:
    m=0 if r=='42' else ms.get(r,''); w.writerow(['42 measures' if r=='42' else r,m]+[round(float(y),4) for a in A for y in f(a,r)]); print(f"{r:32s} ms {m if m=='' else round(float(m),4)} | "+' | '.join(f"{a} {f(a,r)[0]:.4g} ({f(a,r)[1]:.2g})" for a in A))
print({a:len(D[a]) for a in A})
q='latin_cut_leaf'
for a in ('gart_take','gart_none','h1511_take','h1511_drink','latin_full_leaf'):
    x,y=f(a,'42'),f(q,'42'); s=(x[1]**2+y[1]**2)**.5; d=x[0]-y[0]; c=f(a,'commonest vord')[0]-ms['commonest vord']; p=f(a,'different per 1,000')[0]-ms['different per 1,000']; l=[f(a,z)[0]/f(q,z)[0] for z in rows[8:10]]; o=f(a,rows[10])[0]
    T=[d<=s,abs(c)<=.01,abs(p)<=.03,min(l)>=.8,o>=.8,f(a,'read back')[0]==1]; F=d>2*s or abs(c)>.02
    print(f"{a}: 42 gap to cut Latin {d:+.2f}, combined SD {s:.2f}, ratio {abs(d)/s:.1f} | commonest off by {c*100:+.2f} pts | per 1,000 off {p:+.3f} | lines {l[0]:.0%} {l[1]:.0%} | tall {o:.2f} | tests {T} -> {'FAILS' if F else 'HOLDS' if all(T) else 'PARTIAL'}")
