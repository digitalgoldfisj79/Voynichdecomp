"""T144: the blind judge's marks. P = Baseline v1, Q = Kinds and Places read at medium effort, R = the same at low effort"""
import numpy as np,csv,collections
key={'-'.join(l.split('|')[:2]):l.strip().split('|')[2:] for l in open('/home/claude/gen2/work/key.txt')}; J=[l.split() for l in open('/home/claude/gen2/work/judge.txt')]; assert [j[0] for j in J]==list(key); M=np.array([[int(x) for x in j[1:]] for j in J]); inv=dict(P=0,Q=9,R=1); nm=dict(P='Baseline v1',Q='Kinds and Places, reader at medium effort',R='Kinds and Places, reader at low effort')
R=[['system','facts','recovered','ambiguous','missing','share recovered','share at least pointed to','invented','invented for each recovered']]
for i,k in enumerate('PQR'): x=M[:,i]; n=len(x); R.append([nm[k],n,(x==2).sum(),(x==1).sum(),(x==0).sum(),round((x==2).mean(),3),round((x>0).mean(),3),inv[k],round(inv[k]/max(1,(x==2).sum()),2)])
for r in R: print(*r,sep=' | ')
for i,k in((1,'Q'),(2,'R')):
    for t,f in(('recovered',lambda x:x==2),('recovered or pointed to',lambda x:x>0)): d=f(M[:,i]).astype(float)-f(M[:,0]); se=d.std(ddof=1)/len(d)**.5; print(nm[k],t,'over Baseline v1 %+.3f, SE %.3f, ratio %.1f'%(d.mean(),se,d.mean()/se))
T=collections.defaultdict(lambda:[0,0,0,0])
for j,m in zip(J,M): 
    for g in(key[j[0]][0],j[0].split('-')[0]): T[g][0]+=1; [T[g].__setitem__(i+1,T[g][i+1]+(m[i]==2)) for i in range(3)]
print('type or passage: facts, recovered by v1, K&P medium, K&P low'); [print(' ',g,v) for g,v in T.items()]
w=csv.writer(open('/home/claude/gen2/out/T144_information.csv','w')); w.writerow(['fact','type','text','Baseline v1','Kinds and Places, medium effort','Kinds and Places, low effort']); [w.writerow([j[0]]+key[j[0]]+[int(x) for x in m]) for j,m in zip(J,M)]; csv.writer(open('/home/claude/gen2/out/T144_information_summary.csv','w')).writerows(R)
