"""T94: proper word list, six lengths, against the old list and both Naibbe versions. Herbal A."""
import csv, collections, pickle, numpy as np
B='/home/claude/fresh_20261223/'; G=B+'ext_naibbe/repo/figure_utils/gaskell_bowern_2022/'; rd=lambda p:{r['text']:r for r in csv.DictReader(open(p,encoding='utf-8',errors='replace'))}
enc=rd(G+'results/metrics_enciphered.csv'); K=[k for k in next(iter(enc.values())) if k!='text']; v=lambda r:np.array([float(r[k]) for k in K]); sd=np.array([v(r) for r in enc.values()]).std(0,ddof=1); g=collections.defaultdict(list)
for t in('t90','t94'):
    for h in '01':
        for x,r in rd(B+f'work/{t}_42/r{h}/metrics.csv').items():
            n=x.split(' - ')[0]
            if n.startswith(('herbalA_','n','manuscriptherbalA')): g[n].append(v(r)/sd)
M=np.mean(g['manuscriptherbalA'],0); print('manuscript runs averaged',len(g['manuscriptherbalA']),'nan',sum(int(np.isnan(x).sum()) for l in g.values() for x in l)); D={k:[float(np.linalg.norm(x-M)) for x in l] for k,l in g.items() if not k.startswith('manu')}
ms=pickle.load(open(B+'work/t90_msherbalA.pkl','rb')); N=pickle.load(open(B+'work/t90n_herbalA.pkl','rb')); A={'herbalA_ours':pickle.load(open(B+'work/t90_herbalA.pkl','rb')),'herbalA_his':N['his'],'herbalA_refit':N['refit'],**{k:pickle.load(open(B+f'work/t94_{k}.pkl','rb')) for k in D if k[0]=='n'}}
O=['herbalA_ours','n104_none','n52_whole','n78_whole','n104_whole','n130_whole','n156_whole','n208_whole','herbalA_his','herbalA_refit']; ROWS=['commonest vord','70 commonest vords','different per 1,000','different vords in all','types seen once','same vord twice running','character entropy','conditional entropy','token lengths misplaced','type lengths misplaced','long-range slope','place in line, first glyph','last glyph to next first','paragraph opens with tall sign','page drift']
m=lambda a:np.mean(D[a]); s=lambda a:np.std(D[a],ddof=1); out=[]
def cmp(a,b): d=m(b)-m(a); c=np.hypot(s(a),s(b)); return d,c,abs(d)/c
near=min(('herbalA_his','herbalA_refit'),key=m); print('nearer Naibbe',near)
for a in O:
    l=[f"v {b.replace('herbalA_','')}: {'nearer' if cmp(a,b)[0]>0 else 'further'} by {abs(cmp(a,b)[0]):.2f}, SD {cmp(a,b)[1]:.2f}, ratio {cmp(a,b)[2]:.1f}" for b in(near,'herbalA_ours','n104_whole') if a!=b]; print(f"{a:14s} n={len(D[a])} 42 {m(a):.2f} (SD {s(a):.2f}) cells {max(z.get('cells',414) for z in A[a])} | "+' | '.join(l))
for b in('n104_whole','n130_whole','n156_whole','herbalA_ours'):
    q=collections.Counter(); w_=collections.defaultdict(list)
    for r in ROWS:
        t=0 if 'misplaced' in r else ms[r]; x=[z[r] for z in A[b]]; y=[z[r] for z in A[near]]; gx,gy=abs(np.mean(x)-t),abs(np.mean(y)-t); w='LEVEL' if abs(gx-gy)<=2*np.hypot(np.std(x,ddof=1),np.std(y,ddof=1)) else 'BETTER' if gx<gy else 'WORSE'; q[w]+=1; w_[w].append(r)
    print(b,'v',near,dict(q),'WORSE:',w_['WORSE'])
R=[['measure','manuscript']+[x for a in O for x in(a.replace('herbalA_','T90 '),'SD')],['42 measures',0]+[round(float(x),3) for a in O for x in(m(a),s(a))]]
for r in ROWS+['cells','read back']:
    R.append([r,0 if 'misplaced' in r else round(float(ms.get(r,0)),4)]+[round(float(f([z.get(r,np.nan) for z in A[a]])),4) for a in O for f in(np.mean,lambda u:np.std(u,ddof=1))]); print(f"{r:32s} ms {R[-1][1]} | "+' | '.join(f"{a.replace('herbalA_','')} {R[-1][2+2*i]:.4g}" for i,a in enumerate(O)))
csv.writer(open(B+'T94_results_table.csv','w')).writerows(R)
