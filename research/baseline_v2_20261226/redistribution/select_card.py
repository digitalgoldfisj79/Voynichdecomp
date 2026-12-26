from common import *
from secondary import Chain,cl
from pairs.choose import profile
from functools import lru_cache
target=loadj('scratch/ms_dev.json')['all']
ms=cl([p['pg'] for p in layout if not p['k']])
def halves(b):return [[w for p in b[h::2] for l in p for w in l] for h in range(2)]
chains=[Chain(w) for w in halves(ms)]
known=[set(w) for w in halves(ms)]
@lru_cache(None)
def cost(h,w):return chains[1-h].bits([w])*(len(w)+1)
def vocab(b):
 flat=[w for p in b for l in p for w in l];n=len(flat)
 surprise=coverage=0
 for h,t in enumerate(halves(b)):
  c=collections.Counter(t)
  surprise+=len(t)*sum(cost(h,w)*v for w,v in c.items())/sum((len(w)+1)*v for w,v in c.items())
  coverage+=sum(v for w,v in c.items() if w in known[1-h])
 ids={w:j for j,w in enumerate(dict.fromkeys(flat))};a=np.array([ids[w] for w in flat]);part=np.arange(n)*32//n;K=len(ids);cn=np.bincount(a,minlength=K)/n
 def I32(x):
  t=np.bincount(x*32+part,minlength=K*32).reshape(K,32)/n;pp=t.sum(0);r,c=np.nonzero(t);v=t[r,c];return float((v*np.log2(v/(cn[r]*pp[c]))).sum())
 rng=np.random.default_rng(0)
 return np.array([surprise/n,coverage/n,I32(a)-np.mean([I32(rng.permutation(a)) for _ in range(3)])])
def fit():
 goal=vocab(ms);scales=rd('unit_ms_0');units=np.array(scales)[[0,7,10]]
 rows=[];menu=loadj('scratch/bmenu.json')
 for j,c in enumerate(menu):
  path=Path(f'scratch/bdev{j}.json')
  if not path.exists():continue
  key='bfit'+str(j)
  if Path('results/'+key+'.pkl').exists():row=rd(key)
  else:
   reps=loadj(path);save('bdev'+str(j),reps)
   voc=np.array([vocab(cl(loadj(f'scratch/btrain{j}_{i}.json'))) for i in range(4)])
   err=np.mean(abs(voc-goal),0);values=np.mean([profile(r['all'],target) for r in reps],0)
   eva=np.mean([r['all']['eva'] for r in reps])
   row=dict(id=j,profile=values[2],fixed=values[0],uniform=values[1],eva=eva,surprise=err[0],known=err[1],parts=err[2],loss=np.mean(err/units))
   save(key,row)
  rows.append(row)
 if len(rows)<3:return
 a,b=rows[:2]
 assert b['id']==1
 for r in rows:
  r['gap']=max(0,b['eva']-r['eva'])/.005+max(0,r['profile']-b['profile'])/.045
  r['score']=r['loss']+5*r['gap']
 ranked=sorted(rows[2:],key=lambda r:(r['gap']>0,r['score'],r['id']))
 print(len(rows),'tested, retained',sum(x['gap']==0 for x in ranked))
 for r in rows[:2]+ranked[:4]:print(r['id'],*(round(float(r[k]),5) for k in ['profile','fixed','uniform','eva','surprise','known','parts','loss','gap']))
 if len(sys.argv)>1:return
 assert len(rows)==len(menu)
 write('balanced_design',rows)
 winner=ranked[0]['id'];p=Path('balance/lock.json')
 if p.exists():assert loadj(p)==menu[winner]
 else:p.write_text(json.dumps(menu[winner])+'\n')
if __name__=='__main__':fit()
