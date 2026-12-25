"""T90: section by section, ours against the nearer of the two Naibbe versions."""
import csv, collections, pickle, numpy as np
B='/home/claude/fresh_20261223/'; G=B+'ext_naibbe/repo/figure_utils/gaskell_bowern_2022/'; rd=lambda p:{r['text']:r for r in csv.DictReader(open(p,encoding='utf-8',errors='replace'))}
enc=rd(G+'results/metrics_enciphered.csv'); K=[k for k in next(iter(enc.values())) if k!='text']; v=lambda r:np.array([float(r[k]) for k in K]); sd=np.array([v(r) for r in enc.values()]).std(0,ddof=1); g=collections.defaultdict(list)
for h in '01': [g[t.split(' - ')[0]].append(v(r)/sd) for t,r in rd(B+f'work/t90_42/r{h}/metrics.csv').items()]
print('texts scored',sum(map(len,g.values())),'nan',int(sum(np.isnan(x).sum() for l in g.values() for x in l)))
SECS=['herbalA','pharma','herbalB','bathing','stars','textB','sky']
ROWS=['commonest vord','70 commonest vords','different per 1,000','different vords in all','types seen once','same vord twice running','character entropy','conditional entropy','token lengths misplaced','type lengths misplaced','long-range slope','place in line, first glyph','last glyph to next first','paragraph opens with tall sign','page drift']
o1=[];o2=[];F={}
for s in SECS:
    M=np.mean(g['manuscript'+s],0); D={a:[float(np.linalg.norm(x-M)) for x in g[f'{s}_{a}']] for a in ('ours','his','refit')}; ms=pickle.load(open(B+f'work/t90_ms{s}.pkl','rb')); O=pickle.load(open(B+f'work/t90_{s}.pkl','rb')); N=pickle.load(open(B+f'work/t90n_{s}.pkl','rb')); A={'ours':O,'his':N['his'],'refit':N['refit']}
    best=min(('his','refit'),key=lambda a:np.mean(D[a])); m=lambda a:np.mean(D[a]); S=lambda a:np.std(D[a],ddof=1); d=m(best)-m('ours'); c=np.hypot(S('ours'),S(best)); V='AHEAD' if d>2*c else 'BEHIND' if d<-2*c else 'LEVEL'; noise=np.mean([np.linalg.norm(x-M) for x in g['manuscript'+s]])
    cnt={}
    for b in ('his','refit'):
        q=collections.Counter()
        for r in ROWS:
            if s=='sky' and 'paragraph' in r: continue
            t=0 if 'misplaced' in r else ms[r]; x=[z[r] for z in O]; y=[z[r] for z in A[b]]; gx,gy=abs(np.mean(x)-t),abs(np.mean(y)-t); e=2*np.hypot(np.std(x,ddof=1),np.std(y,ddof=1)); w='LEVEL' if abs(gx-gy)<=e else 'BETTER' if gx<gy else 'WORSE'; q[w]+=1
            o2.append([s,r,round(float(t),4)]+[round(float(f([z[r] for z in A[a]])),4) for a in ('ours','his','refit') for f in (np.mean,lambda u:np.std(u,ddof=1))]+[b,w])
            F[(s,b,r)]=w
        cnt[b]=q
    print(f"{s:8s} ours {m('ours'):.2f} ({S('ours'):.2f}) | his {m('his'):.2f} ({S('his'):.2f}) | refit {m('refit'):.2f} ({S('refit'):.2f}) | nearer: {best} gap {d:+.2f} SD {c:.2f} ratio {abs(d)/c:.1f} {V} | v his {dict(cnt['his'])} | v refit {dict(cnt['refit'])} | one manuscript run from its mean {noise:.2f} | cells {max(z['cells'] for z in O)} read back {np.mean([z['read back'] for z in O]):.0%}")
    dh=m('his')-m('ours'); ch=np.hypot(S('ours'),S('his')); o1.append([s]+[round(float(z),3) for z in (m('ours'),S('ours'),m('his'),S('his'),m('refit'),S('refit'))]+[best,round(float(d),3),round(float(c),3),round(float(abs(d)/c),2),V,round(float(dh/ch),2)]+[cnt[b][w] for b in ('his','refit') for w in ('BETTER','LEVEL','WORSE')])
csv.writer(open(B+'T90_sections_table.csv','w')).writerows([['section','ours, 42 measures','SD','Naibbe his own','SD','Naibbe refitted','SD','nearer Naibbe','our lead','combined SD','ratio','verdict','ratio against his own']+[f'rows {w} v {b}' for b in ('his own','refitted') for w in ('better','level','worse')]]+o1)
csv.writer(open(B+'T90_rows_table.csv','w')).writerows([['section','row','manuscript','ours','SD','Naibbe his own','SD','Naibbe refitted','SD','judged against','ours is']]+o2)
print('\nrow by row, sections better/level/worse')
for r in ROWS: print(f'{r:32s}',*(f"v {b}: {dict(collections.Counter(F[(s,b,r)] for s in SECS if (s,b,r) in F))}" for b in ('his','refit')))
