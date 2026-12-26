from balance.statsB import *
def wins(stage,n):
 ms=loadj('scratch/ms_full.json')
 z=[rd('bal_'+stage+str(i)) for i in range(n)]
 swap=2*((np.arange(1<<n)[:,None]>>np.arange(n))&1)-1
 out=[]
 for k in ['ref','first']:
  for metric in ['profile','eva']:
   def loss(v,s):
    return profile(v,ms[s])[2] if metric=='profile' else abs(v['eva']-ms[s]['eva'])
   x,y=[np.array([[loss(r[a][s],s) for s in sections] for r in z]) for a in [k,'next']]
   d=x-y;hist=(swap@d>0).sum(1);w=(d.mean(0)>0).sum()
   out.append(dict(stage=stage,base=k,metric=metric,wins=w,excess=w-hist.mean(),count_sd=hist.std(),p_ge=(hist>=w).mean(),**effect(x.mean(1),y.mean(1))))
 return out
if __name__=='__main__':write('bal_sections',wins('newB',12)+wins('repB',16))
