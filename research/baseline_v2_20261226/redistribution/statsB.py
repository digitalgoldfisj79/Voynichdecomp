from common import *
from branch.score import effect,distance,grammar
from branch.votes import count
from pairs.choose import profile
from secondary import NAMES,compare
armsB={'newB':dict(ref='baseB',first='priorB',next='newBnext',sham='newBsham',oracle='newBoracle',from53='newBfrom53'),'repB':dict(ref='ref',first='next',next='repBnext')}
def contrasts(order):
 return [(a,b) for a in order for b in order if (a in ['ref','first'] and b not in ['ref','first']) or (a in ['first','sham','oracle'] and b=='next') or (a=='ref' and b=='first')]
def take(stage,n):
 rows=[];individual=[];omit=[];aud=[]
 t=loadj('scratch/ms_'+('reserve' if stage=='resB' else 'full')+'.json')
 z=[]
 for i in range(n):
  a=loadj('scratch/log'+stage+str(i)+'.json');x=loadj('scratch/'+stage+str(i)+'.json')
  for k,h in a.items():
   r=x[k]['all']
   assert h['unmatched']==0
   assert h['visible']['n']==r['n'] and h['all']['n']==r['attempts']
   for field in ['notes','glyph','dice','close','second','joined','attempts','n','g']:assert x['ref']['all'][field]==r[field]
   for mode in ['visible','all']:
    for local in ['per_sheet','pooled']:
     r[mode+'_'+local]=h[mode][local]/h[mode]['n']
     if k=='oracle':assert h[mode][local]==0
   aud.append(dict(stage=stage,arm=k,run=i,notes=r['notes'],words=r['n'],close=r['close'],steps=h['steps'],mismatches=h['unmatched'],pooled=h['visible']['pooled'],by_sheet=h['visible']['per_sheet']))
  if stage=='repB':
   for arm,orig in [('ref','ref'),('first','next')]:
    y=rd('fresh'+str(i))[orig]
    assert all(x[arm]['all'][u]==v for u,v in y['all'].items())
  save('bal_'+stage+str(i),x);save('bal_log_'+stage+str(i),a);z.append(x)
 write('bal_'+stage+'_audit',aud)
 names=re.search(r'DOWN=\[(.*?)\]',Path('src/t124_rules.js').read_text())[1].replace("'","").split(',')
 for s,target in t.items():
  def vec(d):
   r=dict(zip(['fixed','uniform','profile'],profile(d,target)))
   for k in ['glyph','eva','avoid','seek','types','repeat','visible_per_sheet','visible_pooled','all_per_sheet','all_pooled']:
    if k in d:r[k]=d[k]
   for k in ['close','g','c','dice','joined']:r[k]=100*d[k]/d['notes']
   return r
  m={k:[vec(x[k][s]) for x in z] for k in z[0]}
  for a,b in contrasts(m):
   h=dict(scope=s,base=a,test=b)
   for k in m[a][0]:
    l,r=[np.array([u[k] for u in m[v]]) for v in [a,b]]
    mu=target[k] if k in ['glyph','eva','avoid','seek','types','repeat'] else 0
    rows.append(dict(**h,metric=k,target=mu,before=l.mean(),after=r.mean(),**effect(abs(l-mu),abs(r-mu))))
   if s=='all':
    e=np.array(target['exp'][:17]);mu=np.array(target['obs'][:17])/e
    v,w=[np.array([np.array(x[p][s]['obs'][:17])/np.array(x[p][s]['exp'][:17]) for x in z]) for p in [a,b]]
    assert np.isfinite(v+w).all()
    for j,name in enumerate(names):
     individual.append(dict(**h,pair=name,target=mu[j],before=v[:,j].mean(),after=w[:,j].mean(),**effect(abs(v[:,j]-mu[j]),abs(w[:,j]-mu[j]))))
     weight=e.copy();weight[j]=0;weight/=weight.sum()
     omit.append(dict(**h,omitted=name,**effect(abs(v-mu)@weight,abs(w-mu)@weight)))
 write('bal_'+stage+'_focus',rows);write('bal_'+stage+'_per',individual);write('bal_'+stage+'_omit',omit)
def voc(stage,n,small=False):
 m=rd('f16_ms_0');units=rd('unit_ms_0');rows=[];out=[]
 d={k:np.array([rd(f'f16_{p}_{i}') for i in range(n)]) for k,p in armsB[stage].items() if not small or k in ['ref','first','oracle','sham','from53']}
 for a,b in contrasts(d):
  x,y=d[a],d[b];_,_,v,g,spread=compare(m,units,y,x)
  for j,u in enumerate(NAMES):
   rows.append(dict(base=a,test=b,measure=u,target=m[j],unit=units[j],before=x[:,j].mean(),after=y[:,j].mean(),vote=v[j],**effect(abs(x[:,j]-m[j]),abs(y[:,j]-m[j]))))
  for omit in [-1,0,7,10]:
   keep=[j for j in (0,7,10) if j!=omit]
   out.append(dict(base=a,test=b,omit=omit,**effect(*[(abs(t-m)/units)[:,keep].mean(1) for t in (x,y)])))
 tag=stage+('_aux' if small else '')
 write('bal_'+tag+'_16',rows);write('bal_'+tag+'_terms',out)
def full(stage,n):
 results=[]
 for a in ['ref','first']:
  k=stage+a
  args=(k,armsB[stage][a],armsB[stage]['next'],n)
  distance(*args);grammar(*args);results.append(count(k))
 write('bal_'+stage+'_votes',results)
if __name__=='__main__':
 for stage,n in [('newB',12),('repB',16),('resB',12)]:
  if stage not in sys.argv and 'all' not in sys.argv:continue
  take(stage,n)
  if stage!='resB' and 'focus' not in sys.argv:
   if 'aux' in sys.argv:voc(stage,n,True)
   else:voc(stage,n);full(stage,n)
