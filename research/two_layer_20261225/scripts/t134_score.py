"""T134: 42-measure distances of the one-sheet and two-sheet builds, nine sections together, by section, and with order shuffled; Naibbe and baseline from T126's stored figures"""
import csv,glob,collections,numpy as np
B='/home/claude/fresh_20261223/'; rd=lambda p:[r for r in csv.DictReader(open(p,encoding='utf-8',errors='replace')) if r['text']!='text']; R=rd(B+'review_v1/pack1/measure_42/metrics_enciphered.csv'); K=[k for k in R[0] if k!='text']; v=lambda r:np.array([float(r[k]) for k in K]); sd=np.array([v(r) for r in R]).std(0,ddof=1); V=collections.defaultdict(list)
for p in [B+'review_v1/pack2/results/42_measures_every_text.csv']+sorted(glob.glob(B+'work/t134/metrics_[01].csv')):
    for r in rd(p): V[tuple(r['text'].split(' - ')[0].split('@'))].append(v(r)/sd)
for r in rd(B+'work/t134/metrics_shuffled_T133.csv'): V['shuf',{'build':'ours','naibbe_refitted':'refit','naibbe_A_recipe':'hisA','naibbe_published':'published','dealt_by_place':'byplace','ms':'ms'}[r['text'].split(' - ')[0]]].append(v(r)/sd)
out=[['pages','set','texts','distance','SD','nearest Naibbe','its distance','its SD','lead over it','combined SD','ratio','worse than nine sheets by','ratio']]; S=lambda x:(np.mean(x),np.std(x,ddof=1))
for s in ['whole','herbalA','herbalB','astro','text','zodiac','baths','rosettes','pharma','stars','shuf']:
    T=np.mean(V[s,'ms'],0); D={a:[np.linalg.norm(x-T) for x in V[s,a]] for a in ('ours','TWO','ONE','published','hisA','refit','byplace') if (s,a) in V}; b=min(('published','hisA','refit'),key=lambda a:np.mean(D[a])); nb=S(D[b]); no=S(D['ours']); line=f'{s:9s} nearest Naibbe {b:9s} {nb[0]:.2f} ({nb[1]:.2f})  dealt {np.mean(D["byplace"]):.2f}'
    for a in ('ours','TWO','ONE'):
        m=S(D[a]); c=np.hypot(m[1],nb[1]); w=np.hypot(m[1],no[1]); line+=f' | {dict(ours="NINE").get(a,a)} {m[0]:.2f} ({m[1]:.2f}) lead {nb[0]-m[0]:+.2f} ratio {(nb[0]-m[0])/c:.1f}'; out.append([s,dict(ours='NINE').get(a,a),len(D[a])]+[f'{x:.3f}' for x in m]+[b]+[f'{x:.3f}' for x in (*nb,nb[0]-m[0],c,(nb[0]-m[0])/c,m[0]-no[0],(m[0]-no[0])/w)])
    print(line)
for r in out[1:]:
    if r[0] in('whole','shuf') and r[1]!='NINE': print(r[0],r[1],'worse than nine sheets by',r[-2],'ratio',r[-1])
csv.writer(open(B+'T134_42_measures.csv','w')).writerows(out)
