from branch.score import *
def check(stage,n):
 target=rd('v2_target_'+stage)['all']
 t=np.array(target['obs'][:17])/np.array(target['exp'][:17])
 weights=np.array(target['exp'][:17]);weights=weights/weights.sum()
 z=[rd(stage+'summary'+str(i)) for i in range(n)]
 out=[]
 for arm in list(z[0])[1:]:
  pair=[];work=[];perbook=[]
  for a in ['old',arm]:
   u=[b[a]['all'] for b in z]
   pair.append(np.array([abs(np.array(x['obs'][:17])/np.array(x['exp'][:17])-t) for x in u]))
   work.append(np.array([[100*(x['dice']+x['close'])/x['notes'],100*x['close']/x['n'],100*x['dice']/x['n'],100*x['second']/x['n']] for x in u]))
   perbook.append(np.array([x['notes'] for x in u]))
  def add(m,x,y):out.append(dict(arm=arm,test=m,**effect(x,y)))
  add('fixed manuscript weights',*[x@weights for x in pair])
  add('uniform weights',*[x.mean(1) for x in pair])
  for j in range(17):
   w=weights.copy();w[j]=0;w/=w.sum()
   add('drop pair '+str(j+1),*[x@w for x in pair])
  for j,k in enumerate(['throws plus closes per 100 notes','close per 100 words','throws per 100 words','second per 100 words']):add(k,*[x[:,j] for x in work])
 write('v2_'+stage+'_sensitivity',out)
if __name__=='__main__':
 for stage,n in [('full',10),('sync',20),('reserve',20)]:check(stage,n)
