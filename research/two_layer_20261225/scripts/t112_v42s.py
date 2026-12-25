import sys,glob,collections,pickle,numpy as np
B='/home/claude/fresh_20261223/'; sys.path.insert(0,B+'scripts'); import t95_table as T_
D=collections.defaultdict(dict); V=collections.defaultdict(list)
for p in glob.glob(B+'work/t112_42/*/r?/metrics.csv'):
    for x,r in T_.rd(p).items():
        if '@' in x: s,t=x.split(' - ')[0].split('@'); z=T_.v(r)/T_.sd-T_.M[s]; D[s,t][int(x.split(' - ')[1][:2])]=float(np.linalg.norm(z)); V[s,t].append(z)
REF={'herbalA':(1.97,2.92),'bathing':(3.11,5.07),'herbalB':(2.12,2.69),'stars':(2.18,2.75),'pharma':(2.17,None),'sky':(None,None)}
if __name__=='__main__':
    for k in sorted(D): x=np.array(list(D[k].values())); print(k,f"{x.mean():.2f} ({x.std(ddof=1):.2f}) n {len(x)} | old best {REF[k[0]][0]} nearer Naibbe {REF[k[0]][1]}")
