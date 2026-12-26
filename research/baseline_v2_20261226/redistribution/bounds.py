from common import *
from pairs.choose import profile
from branch.score import effect
def details(stage,n):
 z=[rd('bal_'+stage+str(i)) for i in range(n)]
 t=loadj('scratch/ms_'+('reserve' if stage=='resB' else 'full')+'.json')
 q=[s for s in sections if s in t]
 out=[]
 for a in ['ref','first']:
  for k in ['profile','eva']:
   def loss(s,x):
    if k=='profile':return profile(x,t[s])[2]
    return abs(x[k]-t[s][k])
   v,w=[np.array([[loss(s,x[p][s]) for s in q] for x in z]) for p in [a,'next']]
   for j,s in enumerate(q+['none']):
    u=[np.delete(d,j,1) if j<len(q) else d for d in [v,w]]
    out.append(dict(stage=stage,comparison=a,metric=k,omitted=s,**effect(*[x.mean(1) for x in u])))
 return out
if __name__=='__main__':
 write('bal_bounds',sum((details(s,n) for s,n in [('newB',12),('repB',16),('resB',12)]),[]))
