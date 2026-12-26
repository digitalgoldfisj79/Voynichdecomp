from common import *
from branch.score import distance,effect,grammar
from branch.votes import count
from pairs.choose import profile
def run(stage,n):
 z=[rd(stage+str(i)) for i in range(n)]
 t=loadj('scratch/ms_'+('reserve' if stage=='spare' else 'full')+'.json')
 save('pair_ms_'+stage,t)
 a=[loadj(f'scratch/audit{stage}{i}.json') for i in range(n)]
 save('pair_trace_'+stage,a)
 qa=[]
 for i,logs in enumerate(a):
  for arm,records in logs.items():
   for s in t:
    if s=='half1':continue
    q=[x for x in records if s=='all' or x['s']==s]
    qa.append(dict(arm=arm,scope=s,seed=i,pages=len(q),different_pages=sum(not x['exact'] for x in q),decisions=sum(x['opportunities'] for x in q),steps=sum(x['events'] for x in q)))
    assert qa[-1]['decisions']==z[i]['ref'][s]['close']
    if arm=='next' and qa[-1]['different_pages']==0:
     for k in ['notes','n','g','close','dice','second','joined','glyph','attempts']:
      assert z[i]['ref'][s][k]==z[i][arm][s][k],k
 write('pair_'+stage+'_checks',qa)
 rows=[];per=[];omit=[]
 keys=re.search(r'DOWN=\[(.*?)\]',Path('src/t124_rules.js').read_text())[1].replace("'","").split(',')
 for s,target in t.items():
  def measures(d):
   c=dict(zip(['fixed','uniform','profile'],profile(d,target)))
   for u in ['glyph','eva','avoid','seek','types','repeat']:c[u]=d[u]
   for u in ['close','dice','second','joined','c','g','n','attempts']:c[u]=100*d[u]/d['notes']
   c['notes']=d['notes']
   return c
  vals={arm:[measures(x[arm][s]) for x in z] for arm in z[0]}
  for old,new in [('ref','next'),('first','next'),('ref','first'),('sham','next'),('ref','sham')]:
   if old not in vals:continue
   h=dict(scope=s,base=old,test=new)
   for k in vals[old][0]:
    v,w=[np.array([x[k] for x in vals[p]]) for p in [old,new]]
    aim=target[k] if k in ('glyph','eva','avoid','seek','types','repeat') else 0
    rows.append(dict(**h,metric=k,target=aim,before=v.mean(),after=w.mean(),**effect(abs(v-aim),abs(w-aim))))
   if s=='all':
    e=np.array(target['exp'][:17]);mu=np.array(target['obs'][:17])/e
    v,w=[np.array([np.array(x[p][s]['obs'][:17])/np.array(x[p][s]['exp'][:17]) for x in z]) for p in [old,new]]
    assert np.isfinite(v+w).all()
    for j,name in enumerate(keys):
     per.append(dict(**h,pair=name,target=mu[j],before=v[:,j].mean(),after=w[:,j].mean(),**effect(abs(v[:,j]-mu[j]),abs(w[:,j]-mu[j]))))
     weight=e.copy();weight[j]=0;weight/=weight.sum()
     omit.append(dict(**h,omitted=name,**effect(abs(v-mu)@weight,abs(w-mu)@weight)))
 write('pair_'+stage+'_focus',rows);write('pair_'+stage+'_per',per);write('pair_'+stage+'_omit',omit)
if __name__=='__main__':
 if 'detail' in sys.argv:
  for stage,n in [('fresh',16),('repeat',10),('spare',16)]:run(stage,n)
 if 'distance' in sys.argv:
  votes=[]
  for stage,x,y,n in [('fresh','ref','next',16),('repeat','baseline','again',10),('earlier','first','next',16)]:
   distance(stage,x,y,n)
   votes.append(count(stage))
  write('pair_votes',votes)
 if 'grammar' in sys.argv:
  for stage,x,y,n in [('fresh','ref','next',16),('repeat','baseline','again',10),('earlier','first','next',16)]:
   grammar(stage,x,y,n)
   m=rd('f16_ms_0');unit=rd('unit_ms_0')
   from secondary import compare,NAMES
   a,b=[np.array([rd(f'f16_{p}_{i}') for i in range(n)]) for p in [x,y]]
   _,_,votes,gap,spread=compare(m,unit,b,a)
   write('pair_'+stage+'_16',[dict(measure=u,unit=unit[j],vote=votes[j],**effect(abs(a[:,j]-m[j]),abs(b[:,j]-m[j]))) for j,u in enumerate(NAMES)])
