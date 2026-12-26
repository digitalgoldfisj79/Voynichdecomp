from common import *
def read(s):return loadj('scratch/'+s+'.json')
def work(x):
 return dict(throws=x['dice']/x['notes'],closing=x['close']/x['notes'],ink=x['g']/x['notes'],tries=x['attempts']/x['notes'],retries=x['second']/x['notes'],notes=x['notes']/x['n'],density=x['g']/x['n'])
def design():
 target=read('ms_dev');names=['glyph','eva','avoid','seek','types','repeat'];scales=np.array([.06,.06,.14,.16,.04,.004])
 results=[]
 for i,c in enumerate(read('recipes')):
  r=read('design'+str(i));save('dev_'+str(i),r)
  def errors(s):
   return np.array([abs(np.mean([v[s][n] for v in r])-target[s][n]) for n in names])/scales
  section=np.mean([errors(s) for s in sections],0);book=errors('all')
  w={n:np.mean([work(o['all'])[n] for o in r]) for n in work(r[0]['all'])}
  if not i:base=w.copy()
  pressure=sum(max(0,(w[n]/base[n]-1)*(-1 if n=='notes' else 1)) for n in ['throws','ink','tries','notes','density'])
  score=(section.mean()+book.mean())/2+4*pressure
  results.append(dict(id=i,**c,score=score,**dict(zip(names,(book+section)/2)),**w))
 write('v2_design',results)
 best=min(results[1:],key=lambda z:z['score'])
 lock=Path('branch/lock.json');recipe=read('recipes')[best['id']]
 if lock.exists():assert loadj(lock)==recipe
 else:lock.write_text(json.dumps(recipe)+'\n')
 print('winning index',best['id'])
if __name__=='__main__':design()
