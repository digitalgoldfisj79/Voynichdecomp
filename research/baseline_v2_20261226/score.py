from common import *
from secondary import compare,NAMES
def effect(a,b):
 d=a-b;n=len(d);g=d.mean();sd=np.linalg.norm(d)/n;z=np.hypot(a.std(ddof=1),b.std(ddof=1))
 return dict(old=a.mean(),candidate=b.mean(),gain=g,null_sd=sd,combined_run_sd=z,signal=int(g>=2*sd)-int(g<=-2*sd),strict=int(g>=2*z)-int(g<=-2*z),drop_seed_min=((g*n-d)/(n-1)).min(),drop_seed_max=((g*n-d)/(n-1)).max())
def distance(stage,A,B,n):
 enc={r['text']:r for r in csv.DictReader(open('data/metrics_enciphered.csv',encoding='utf8',errors='replace'))}
 k=list(next(iter(enc.values())))[1:];assert len(k)==42
 v=lambda r:np.array([float(r[j]) for j in k])
 scale=np.array([v(r) for r in enc.values()]).std(0,ddof=1)
 alt=v(next(r for r in csv.DictReader(open('data/metrics_voynichnaibbe.csv',errors='replace')) if r['text']=='Voynichese - EVA Basic'))/scale
 mat=lambda a,m,s:np.array([v(rd(f'm42_{a}_{i}')[s]) for i in range(m)])/scale
 by={};bounds=[];details=[];norm=lambda a:np.linalg.norm(a,axis=-1)
 for s in parts:
  target=mat('ms',10,s).mean(0);x=mat(A,n,s);y=mat(B,n,s)
  a=x-target;b=y-target
  assert np.isfinite(a+b).all()
  by[s]=np.array([norm(a),norm(b)])
  for j,u in enumerate(k):
   details.append(dict(scope=s,metric=u,target=target[j]*scale[j],before=x[:,j].mean()*scale[j],after=y[:,j].mean()*scale[j],**effect(a[:,j]**2,b[:,j]**2)))
   if s=='all':bounds.append(dict(test='drop_metric',name=u,**effect(*[norm(np.delete(t,j,axis=1)) for t in (a,b)])))
  if s=='all':bounds.append(dict(test='published_target',name='EVA Basic',**effect(norm(x-alt),norm(y-alt))))
 arr=np.array([by[s] for s in sections]);by['equal']=arr.mean(0)
 for j,s in enumerate(sections):bounds.append(dict(test='drop_section',name=s,**effect(*np.delete(arr,j,axis=0).mean(0))))
 bounds.append(dict(test='swap_sections',name='equal',**effect(*arr.mean(2).T)))
 write('v2_'+stage+'_bounds',bounds);write('v2_'+stage+'_components',details)
 write('v2_'+stage+'_42',[dict(scope=s,**effect(*z)) for s,z in by.items()])
 save('v2_'+stage+'_paired',by)
def focus(stage,n):
 ms=loadj('scratch/ms_'+('reserve' if stage=='reserve' else 'full')+'.json');save('v2_target_'+stage,ms)
 runs=[rd(stage+'summary'+str(i)) for i in range(n)]
 if stage=='sync':
  for i,r in enumerate(runs):
   r['concentration']=loadj('scratch/control'+str(i)+'.json');save('control'+str(i),r['concentration'])
 rows=[];pairs=[];lab=[]
 keys=re.search(r'DOWN=\[(.*?)\]',Path('src/t124_rules.js').read_text())[1].replace("'","").split(',')
 for s,t in ms.items():
  def get(a,u):return np.array([r[a][s][u] for r in runs])
  for arm in list(runs[0])[1:]:
   h=dict(scope=s,arm=arm)
   for u in ['glyph','eva','avoid','seek','types','repeat']:
    a,b=[get(p,u) for p in ['old',arm]]
    rows.append(dict(**h,measure=u,target=t[u],before=a.mean(),after=b.mean(),**effect(abs(a-t[u]),abs(b-t[u]))))
   e=np.array(t['exp'][:17]);q=e>0;ratios=np.array(t['obs'][:17])[q]/e[q];prof=[]
   for a in ['old',arm]:
    E=get(a,'exp')[:,:17][:,q];O=get(a,'obs')[:,:17][:,q]
    prof.append(abs(O-E*ratios).sum(1)/E.sum(1))
   rows.append(dict(**h,measure='profile',target=0,before=prof[0].mean(),after=prof[1].mean(),**effect(*prof)))
   if s=='all':
    for j,u in enumerate(keys):
     assert q[j]
     a,b=[get(p,'obs')[:,j]/get(p,'exp')[:,j] for p in ['old',arm]]
     pairs.append(dict(**h,pair=u,target=ratios[j],before=a.mean(),after=b.mean(),**effect(abs(a-ratios[j]),abs(b-ratios[j]))))
   for u in ['notes','dice','close','attempts','second','joined','g','c','n','table','above','bare','g_per_word']:
    def load(p):
     if u=='notes':return get(p,u)
     if u=='g_per_word':return 100*get(p,'g')/get(p,'n')
     return 100*get(p,u)/get(p,'notes')
    lab.append(dict(**h,measure=u,**effect(load('old'),load(arm))))
 for name,z in [('focus',rows),('avoided',pairs),('work',lab)]:write('v2_'+stage+'_'+name,z)
def grammar(stage,A,B,n):
 g=rd('g25_ms_0');names=list(g);truth=np.array(list(g.values()))
 rules=Path('src/score.js').read_text().splitlines()
 one,ban,nil,nxt,line=json.loads(subprocess.check_output(['node','-e','\n'.join(rules[3:5])+';console.log(JSON.stringify([ONE,BAN,NIL,NEXT,LINE]))']))
 b=np.array([int(n in one) for n in names])
 def held(x):
  z=(x-b)/(truth-b);o=(z>=2/3)&(z<=1.5)
  for u in ban:o[...,names.index(u)]=x[...,names.index(u)]<=5
  for u in nil:o[...,names.index(u)]=abs(x[...,names.index(u)])<=.02
  o[...,names.index(nxt)]=abs(x[...,names.index(nxt)]-1)<=.1
  return o
 x,y=[np.array([[rd(f'g25_{p}_{i}')[u] for u in names] for i in range(n)]) for p in [A,B]]
 a=x.mean(0);c=y.mean(0)
 swap=np.arange(2**n) if n==10 else np.random.default_rng(713).integers(0,2**n,25000)
 w=((swap[:,None]>>np.arange(n))&1)@(y-x)/n
 votes=held(c-w).astype(int)-held(a+w).astype(int)
 write('v2_'+stage+'_25',[dict(measure=u,target=truth[j],before=a[j],after=c[j],v1_pass=int(held(a)[j]),v2_pass=int(held(c)[j]),pass_sd=votes[:,j].std(),**effect(abs(x[:,j]-truth[j]),abs(y[:,j]-truth[j]))) for j,u in enumerate(names)])
 write('v2_'+stage+'_checks',[dict(v1_pass=held(a).sum(),v2_pass=held(c).sum(),net=int(held(c).sum())-int(held(a).sum()),null_sd=votes.sum(1).std())])
 if stage=='full':
  m=np.array(rd('f16_ms_0'));s=rd('unit_ms_0')
  x,y=[np.array([rd(f'f16_{p}_{i}') for i in range(n)]) for p in [A,B]]
  _,_,votes,gap,spread=compare(m,s,y,x)
  write('v2_full_16',[dict(measure=u,unit=s[j],vote=votes[j],**effect(abs(x[:,j]-m[j]),abs(y[:,j]-m[j]))) for j,u in enumerate(NAMES)])
if __name__=='__main__':
 for stage,a,b,n in [('full','baseline','candidate',10),('sync','syncold','syncv2',20)]:
  focus(stage,n)
  if stage=='full' or 'final' in sys.argv:distance(stage,a,b,n)
  if stage=='full' or 'final' in sys.argv:grammar(stage,a,b,n)
 focus('reserve',20)
