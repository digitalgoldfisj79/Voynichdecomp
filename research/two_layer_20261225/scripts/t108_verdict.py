import sys,glob,re,collections,csv,pickle,numpy as np
B='/home/claude/fresh_20261223/'; sys.path.insert(0,B+'scripts'); import t95_table as T_
D=collections.defaultdict(dict); ms=[]
for p in glob.glob(B+'work/t108_42/*/r?/metrics.csv'):
    for x,r in T_.rd(p).items():
        if '@' in x: s,t=x.split(' - ')[0].split('@'); D[t,s][int(x.split(' - ')[1][:2])]=float(np.linalg.norm(T_.v(r)/T_.sd-T_.M[s]))
S=['herbalB','stars','bathing']; OUT,ARMS=pickle.load(open(B+'work/t108_shape.pkl','rb')); E=OUT; rows=[['version']+[f'42 measures {s}' for s in S]+['mean']+[f'endings {s}' for s in S]+['mean','gap miss']]
O={s:np.array(list(D['own',s].values())) for s in S}
for a in ('own','order','shared','fitted','fitfronts'):
    z=[np.array(list(D[a,s].values())) for s in S]; e=E['our endings',a][0]; e0=E['our endings','own'][0]; r=[(x.mean()-O[s].mean())/np.hypot(x.std(ddof=1),O[s].std(ddof=1)) for x,s in zip(z,S)]; q=(e.mean(0)-e0.mean(0))/np.hypot(e.std(0,ddof=1),e0.std(0,ddof=1))
    print(f"{a:10s} 42:",'  '.join(f'{s} {x.mean():.2f} ({x.std(ddof=1):.2f}) {k:+.1f}SD' for s,x,k in zip(S,z,r)),f"mean {np.mean([x.mean() for x in z]):.2f} | endings",' '.join(f'{m:.3f} ({k:+.1f}SD)' for m,k in zip(e.mean(0),q)),f"mean {e.mean():.3f}",'n',[len(x) for x in z]); rows.append([a,*[f'{x.mean():.2f} ({x.std(ddof=1):.2f})' for x in z],round(np.mean([x.mean() for x in z]),2),*e.mean(0).round(3),round(e.mean(),3),round(E['our endings',a][2].mean(),3)])
w=[E['our endings',a][0].mean() for a in ARMS if '_' in a]; f=E['our endings','fitted'][0].mean(); print('fitted right',round(f,3),'wrong',np.round(w,3),'mean',round(np.mean(w),3),'SD',round(np.std(w,ddof=1),3)); rows.append(['fitted, wrong lists (5 dealings)','','','','',*np.mean([E['our endings',a][0].mean(0) for a in ARMS if '_' in a],0).round(3),round(np.mean(w),3),round(np.mean([E['our endings',a][2].mean() for a in ARMS if '_' in a]),3)])
csv.writer(open(B+'T108_results_table.csv','w')).writerows(rows)
