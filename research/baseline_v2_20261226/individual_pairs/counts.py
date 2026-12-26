from common import *
from pairs.choose import profile
from branch.score import effect
def count(s,n):
 t=rd('pair_ms_'+s)
 z=[rd(s+str(i)) for i in range(n)]
 def error(x):
  return np.array([profile(x[k],t[k])[2] for k in sections])
 def individual(x):
  ratio=lambda a:np.array(a['obs'][:17])/np.array(a['exp'][:17])
  return abs(ratio(x['all'])-ratio(t['all']))
 rows=[]
 for name,calc in [('profile_by_section',error),('individual_pairs',individual)]:
  if name=='profile_by_section' and s=='spare':continue
  x,y=[np.array([calc(u[k]) for u in z]) for k in ['ref','next']]
  d=x-y;keep=np.any(d!=0,axis=0);d=d[:,keep]
  swap=2*((np.arange(1<<n)[:,None]>>np.arange(n))&1)-1
  counts=(swap@d>1e-12).sum(1)
  wins=int((d.mean(0)>1e-12).sum())
  rows.append(dict(stage=s,metric=name,closer=wins,unchanged=int((~keep).sum()),further=d.shape[1]-wins,excess=wins-counts.mean(),count_sd=counts.std(),p_ge=(counts>=wins).mean(),**effect(x.mean(1),y.mean(1))))
  save('pair_'+s+'_'+name+'_count',np.bincount(counts))
 return rows
if __name__=='__main__':write('pair_counts',sum((count(s,n) for s,n in [('fresh',16),('repeat',10),('spare',16)]),[]))
