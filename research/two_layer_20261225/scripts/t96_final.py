import sys,glob,csv,pickle,collections,numpy as np,subprocess
B='/home/claude/fresh_20261223/'; sys.path.insert(0,B+'scripts'); import t95_table as T
for p in glob.glob(B+'work/t96_42/*/r?/metrics.csv'):
    for x,r in T.rd(p).items(): k=x.split(' - ')[0]; s,t=k.split('@'); T.D['T96 '+t].setdefault(s,[]).append(float(np.linalg.norm(T.v(r)/T.sd-T.M[s])))
S=['herbalA','bathing','herbalB','stars','pharma']; O={s:pickle.load(open(B+f'work/t96_fin_{s}.pkl','rb')) for s in S}; R=[['section','build','42 measures','SD','nearer Naibbe','SD','lead over SD','order (bits)','SD','manuscript order','null SD','order gap over SD','order match','cells','read back']]
names={'across':'medium78_h5t6_single_f1_w2_final','downpar':'T96 downpar_medium78_f1_final','tall1':'T96 tall1_medium78_f1_final','both':'T96 both_medium78_f1_final'}
for r,t in names.items():
    ah=ma=0; print('\n'+r,'mean',round(np.mean([np.mean(T.D[t][s]) for s in S]),2))
    for s in S:
        d=T.D[t][s]; b=min(('T90 his','T90 refit'),key=lambda q:np.mean(T.D[q][s])); n=T.D[b][s]; z=(np.mean(n)-np.mean(d))/np.hypot(np.std(d,ddof=1),np.std(n,ddof=1)); m,ms=O[s]['manuscript']; x,xs=O[s][r]; q=(x-m)/np.hypot(xs,ms); ah+=z>2; ma+=abs(q)<=2
        P=pickle.load(open(B+(f'work/t96_pk/{s}@{r}_medium78_f1_final.pkl' if r!='across' else f'work/t95_pk/{s}@medium78_h5t6_single_f1_w2_final.pkl'),'rb')); c=max(u['cells'] for u in P); rb=min(u['read back'] for u in P)
        print(f"  {s:8s} 42: {np.mean(d):.2f} ({np.std(d,ddof=1):.2f}, n {len(d)}) v {np.mean(n):.2f} ({np.std(n,ddof=1):.2f}) ratio {z:.1f} | order {x:+.3f} ({xs:.3f}) v manuscript {m:+.3f} ({ms:.3f}) gap/SD {q:+.1f} | cells {c} read {rb:.0%} | twice running {np.mean([u['same vord twice running'] for u in P]):.2%}"); R.append([s,r]+[round(float(y),4) for y in(np.mean(d),np.std(d,ddof=1),np.mean(n),np.std(n,ddof=1),z,x,xs,m,ms,q)]+['yes' if abs(q)<=2 else 'no',c,rb])
    print('  ahead in',ah,'| order matches in',ma,'| MENDED' if ah>=4 and ma>=4 else '| not mended')
csv.writer(open(B+'T96_final_table.csv','w')).writerows(R)
