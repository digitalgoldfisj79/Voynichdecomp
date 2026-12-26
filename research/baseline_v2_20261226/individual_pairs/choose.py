from common import *
def profile(x,t):
 e=np.array(t['exp'][:17]);q=e>0;mu=np.array(t['obs'][:17])[q]/e[q]
 v=np.array(x['exp'][:17])[q];o=np.array(x['obs'][:17])[q]
 err=abs(np.divide(o,v,where=v>0,out=np.zeros_like(v))-mu)
 return np.array([np.average(err,weights=e[q]),err.mean(),np.average(err,weights=v)])
def fit(preview=False):
 menu=loadj('scratch/menu.json');t=loadj('scratch/ms_dev.json');rows=[]
 for j,m in enumerate(menu):
  p=Path(f'scratch/pfit{j}.json')
  if preview and not p.exists():continue
  z=loadj(p)
  if not preview:save('pfit'+str(j),z)
  if not z:continue
  assert len(z)==5
  def mean(s,k):return np.mean([b[s][k] for b in z])
  def cost(s):
   # Fixed reference, equal pairs and simulated expectation. Last is stable on sparse sections.
   vals=np.mean([profile(b[s],t[s]) for b in z],0)
   return vals if s=='all' else vals[2]
  equal=np.mean([cost(s) for s in sections])
  fixed,uniform,prev=cost('all')
  eva=mean('all','eva');glyph=mean('all','glyph')
  rows.append(dict(index=j,fixed=fixed,uniform=uniform,profile=prev,equal=equal,eva=eva,glyph=glyph,seek=mean('all','seek'),avoid=mean('all','avoid'),letters=mean('all','c'),cost=(fixed+uniform+prev+equal)/4))
 if len(rows)<2:return
 for x in rows:
  x['retains']=int(x['eva']>=max(rows[0]['eva'],rows[1]['eva']) and x['glyph']>=rows[0]['glyph'])
  x['shortfall']=max(0,max(rows[0]['eva'],rows[1]['eva'])-x['eva'])
  x['rank_cost']=x['cost']+3*x['shortfall']
 candidates=[x for x in rows if x['index']>=2]
 if not candidates:return
 best=min(candidates,key=lambda x:(-x['retains'],x['rank_cost'],x['index']))
 print('eligible',len(candidates),'retained',sum(x['retains'] for x in candidates))
 for x in rows[:2]+sorted(candidates,key=lambda x:(-x['retains'],x['rank_cost']))[:5]:
  print(x['index'],menu[x['index']],*(round(float(x[k]),5) for k in ('fixed','uniform','profile','equal','eva','glyph','seek','avoid','letters','cost')))
 if not preview:
  write('pair_design',rows)
  key=Path('pairs/lock.json');lock=menu[best['index']]
  if key.exists():assert loadj(key)==lock
  else:key.write_text(json.dumps(lock)+'\n')
if __name__=='__main__':fit(len(sys.argv)>1)
