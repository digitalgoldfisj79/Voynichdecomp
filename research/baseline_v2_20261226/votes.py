from common import *
def count(stage):
 by=rd('v2_'+stage+'_paired')
 d=np.stack([by[s][0]-by[s][1] for s in sections],1)
 n=len(d);hist=np.zeros(10,dtype=np.int64);ties=0
 for j in range(0,1<<n,16384):
  m=2*((np.arange(j,min(j+16384,1<<n))[:,None]>>np.arange(n))&1)-1
  z=m@d;ties+=(z==0).sum()
  hist+=np.bincount((z>0).sum(1),minlength=10)
 assert ties==0 and hist.sum()==1<<n
 save('v2_'+stage+'_hist',hist)
 o=(d.mean(0)>0).sum()
 return dict(stage=stage,closer=o,net_over_half=o-4.5,null_sd=np.sqrt(hist@((np.arange(10)-4.5)**2)/hist.sum()),p_ge=hist[o:].sum()/hist.sum())
if __name__=='__main__':write('v2_votes',[count(s) for s in ['full','sync']])
