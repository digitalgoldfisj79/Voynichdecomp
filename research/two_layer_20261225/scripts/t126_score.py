"""T126 scoring: distance on the 42 measures, his Figure 6 way (each measure divided by its spread over his reference texts)."""
import csv,glob,collections,sys,numpy as np
B='/home/claude/fresh_20261223/'; G=B+'ext_naibbe/repo/figure_utils/gaskell_bowern_2022/'; rd=lambda p:{r['text']:r for r in csv.DictReader(open(p,encoding='utf-8',errors='replace'))}
enc=rd(G+'results/metrics_enciphered.csv'); K=[k for k in next(iter(enc.values())) if k!='text']; v=lambda r:np.array([float(r[k]) for k in K]); C=np.array([v(r) for r in enc.values()]); sd=C.std(0,ddof=1); vn=rd(G+'newresults/metrics_voynichnaibbe.csv'); nb=rd(G+'newresults/metrics_naibbe.csv'); HIS=v(vn['Voynichese - EVA Basic'])/sd
corp=np.array([np.linalg.norm(v(r)/sd-HIS) for t,r in enc.items() if not t.startswith('Voynichese')]); V=collections.defaultdict(list)
for p in glob.glob(B+'work/t126/run/*/metrics.csv'):
    for t,r in rd(p).items(): V[tuple(t.split(' - ')[0].split('@'))].append(v(r)/sd)
SEC=['herbalA','herbalB','astro','text','zodiac','baths','rosettes','pharma','stars']; N={'herbalA':'Herbal A','herbalB':'Herbal B','astro':'Astronomy','text':'Text and marginalia','zodiac':'Zodiac','baths':'Baths','rosettes':'Rosettes','pharma':'Pharmaceutical','stars':'Stars'}
ms=lambda x:(float(np.mean(x)),float(np.std(x,ddof=1))); D=lambda k,t:[float(np.linalg.norm(x-t)) for x in V[k]]; f=lambda m:f'{m[0]:.2f} ({m[1]:.2f})'; rows=[]
def comp(o,b): s=np.hypot(o[1],b[1]); return (b[0]-o[0])/s
print('(1) HIS TARGET, EVA Basic, whole manuscript; measures',len(K),'reference texts',len(enc)); pub=ms([np.linalg.norm(v(r)/sd-HIS) for r in nb.values()]); print('  his 20 texts, his own figures',f(pub),'n',len(nb)); rows.append(['his target','his 20 texts, his own figures',*pub,len(nb)])
A=['ours','frozen','T122D','byplace','published','hisA','refit','ms','mshalf0','mshalf1']
for a in A:
    x=D(('whole',a),HIS)
    if len(x)>1: m=ms(x); print(f'  {a:10s}',f(m),'n',len(x),'nearer than',round(100*float(np.mean(corp>m[0])),1),'% of his reference texts'); rows.append(['his target',a,*m,len(x)])
print('(2) SAME PAGES, ZL3b, nine sections together'); T=np.mean(V['whole','ms'],0); R={}
for a in A:
    x=D(('whole',a),T)
    if len(x)>1: R[a]=ms(x); print(f'  {a:10s}',f(R[a]),'n',len(x)); rows.append(['same pages',a,*R[a],len(x)])
h=[float(np.linalg.norm(np.mean(V['whole','mshalf0'],0)-np.mean(V['whole','mshalf1'],0)))]; print('  one half of the manuscript against the other',round(h[0],2)); rows.append(['same pages','half against half',h[0],'',1])
if 'hisA' in R:
    b=min(('published','hisA','refit'),key=lambda a:R[a][0]); print('  best Naibbe',b,'| ours nearer by',round(R[b][0]-R['ours'][0],2),'=',round(comp(R['ours'],R[b]),1),'SD | this morning\'s rules moved it',round(R['ours'][0]-R['T122D'][0],2),'=',round(-comp(R['ours'],R['T122D']),1),'SD')
print('(3) SECTION BY SECTION')
for s in SEC:
    if len(V[s,'ms'])<5: continue
    T=np.mean(V[s,'ms'],0); r={a:ms(D((s,a),T)) for a in ('ours','byplace','hisA','refit','ms') if len(V[s,a])>1}
    if 'ours' not in r or 'hisA' not in r or 'refit' not in r: continue
    b=min(('hisA','refit'),key=lambda a:r[a][0]); z=comp(r['ours'],r[b]); print(f'  {N[s]:20s}',' | '.join(f'{a} {f(r[a])}' for a in r),'| best Naibbe',b,'ours nearer by',round(z,1),'SD','AHEAD' if z>=2 else 'BEHIND' if z<=-2 else 'level'); [rows.append([N[s],a,*r[a],len(V[s,a])]) for a in r]
if len(sys.argv)>1:
    print('(4) WHERE: signed gap on the nine sections together, in reference spreads'); T=np.mean(V['whole','ms'],0); g={a:np.mean(V['whole',a],0)-T for a in ('ours','T122D','byplace','hisA','refit')}; print(f"  {'measure':22s}"+''.join(f'{a:>9s}' for a in g)); [print(f'  {K[i]:22s}'+''.join(f'{g[a][i]:+9.2f}' for a in g)) for i in np.argsort(-abs(g['ours']))[:14]]; print('  worst of best Naibbe:',[(K[i],round(float(g['hisA'][i]),2)) for i in np.argsort(-abs(g['hisA']))[:8]])
    print('  measures nearer than hisA:',int(sum(abs(g['ours'])<abs(g['hisA']))),'of',len(K),'| than refit:',int(sum(abs(g['ours'])<abs(g['refit'])))); w=csv.writer(open(B+'T126_42_measures_each.csv','w')); w.writerow(['measure']+list(g)); [w.writerow([K[i]]+[round(float(g[a][i]),4) for a in g]) for i in range(len(K))]
w=csv.writer(open(B+'T126_results_table.csv','w')); w.writerow(['yardstick','text','distance','SD','texts']); w.writerows([[x if isinstance(x,str) else round(x,4) for x in r] for r in rows])
