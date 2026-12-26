from common import *
from branch.score import effect
def inspect():
 rows=loadj('pairs/rows.json');assert list(rows)==sections
 cells=[]
 for s in sections:
  for j,h in enumerate(loadj('work/t122_'+s+'_R4.json')['halves']):
   fr={k:[x or '-' for x in v] for k,v in h['fronts'].items() if k.split('|')[0] in ['y','other']}
   printed=set(itertools.chain.from_iterable(fr.values()))
   for key,after in rows[s][j].items():
    assert key in fr and len(after)==len(fr[key])==18
    for k,(a,b) in enumerate(zip(fr[key],after)):
     if a==b:continue
     assert b in printed
     cells.append(dict(section=s,half=j,row=key,cell=k+1,before=a,after=b))
 write('pair_print',cells)
 qa=[];complexity=[]
 glyph=re.compile('ckh|cth|cph|cfh|ch|sh|.')
 def spellings(pg):
  allg=[glyph.findall(w) for p in pg for l in p for w in l]
  return np.array([len(w) for w in allg]),collections.Counter(x for w in allg for x in w)
 for stage,x,y,n in [('fresh','ref','next',16),('repeat','baseline','again',10),('spare',None,None,16)]:
  lv=[];trace=rd('pair_trace_'+stage)
  for i in range(n):
   r=rd(stage+str(i));a,b=r['ref']['all'],r['next']['all']
   assert all(a[k]==b[k] for k in ['dice','n','g','second','close','joined','notes','attempts','glyph','above','bare','table'])
   rec=trace[i]['next'];assert all(q['exact'] for q in rec) and sum(q['opportunities'] for q in rec)==a['close']
   qa.append(dict(stage=stage,seed=i+dict(fresh=83100,repeat=4000,spare=84100)[stage],pages=len(rec),events=sum(q['events'] for q in rec),differences=sum(not q['exact'] for q in rec),decisions=a['close'],joins=a['joined'],notes=a['notes'],words=a['n'],glyphs=a['g']))
   if x:
    v,w=book(x,i),book(y,i)
    assert [[len(l) for l in p] for p in v]==[[len(l) for l in p] for p in w]
    (a1,c),(b1,d)=spellings(v),spellings(w)
    assert np.array_equal(a1,b1) and a1.sum()==b['g']
    lv.append([[100*sum(z[k] for k in ks)/b['notes'] for ks in [('ch','sh'),('ckh','cth','cph','cfh'),('k','t','p','f')]] for z in [c,d]])
  if x:
   for j,group in enumerate(['ch or sh','ckh cth cph cfh','k t p f']):
    complexity.append(dict(stage=stage,group=group,**effect(*np.array(lv)[:,:,j].T)))
 write('pair_verified',qa);write('pair_shapes',complexity)
if __name__=='__main__':inspect()
