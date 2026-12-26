from common import *
from branch.score import effect
from pairs.choose import profile
from secondary import NAMES,compare,cl,measure,ref
from balance.statsB import voc,armsB
def printed():
 rows=loadj('balance/rows.json');out=[]
 for s in sections:
  for j,h in enumerate(loadj('work/t122_'+s+'_R4.json')['halves']):
   old={k:[f or '-' for f in v] for k,v in h['fronts'].items() if k.split('|')[0] in ('y','other')}
   new={**old,**rows[s][j]}
   assert old.keys()==new.keys()
   assert collections.Counter(sum(old.values(),[]))==collections.Counter(sum(new.values(),[]))
   for k in old:
    assert len(old[k])==len(new[k])==18
    for i,(a,b) in enumerate(zip(old[k],new[k])):
     if a!=b:out.append(dict(section=s,half=j,row=k,cell=i+1,before=a,after=b))
 write('bal_print',out)
def coverage():
 glyph=re.compile('ckh|cth|cph|cfh|ch|sh|.')
 flatten=lambda x:[w for p in x for l in p for w in l]
 rows=[]
 for stage,n in [('newB',12),('repB',16)]:
  for i in range(n):
   z=rd('bal_'+stage+str(i));a=flatten(book(armsB[stage]['ref'],i));b=flatten(book(armsB[stage]['first'],i))
   codes=[len(glyph.findall(w)) for w in a]
   for k,t in (dict(armsB[stage],equal53='equal53eq') if stage=='newB' else armsB[stage]).items():
    w=flatten(book(t,i));assert [len(glyph.findall(u)) for u in w]==codes
    assert len(w)==z['ref']['all']['n']
    rows.append(dict(stage=stage,run=i,arm=k,n=len(w),diff_v1=sum(x!=y for x,y in zip(a,w)),diff_53=sum(x!=y for x,y in zip(b,w)),compound=sum(len(re.findall('ckh|cth|cph|cfh',u)) for u in w)))
 write('bal_words',rows)
def strict():
 q=[rd('bal_more'+str(i)) for i in range(12)];goal=loadj('scratch/ms_full.json')['all']
 m=rd('f16_ms_0')
 out=[]
 for name in ['profile','eva','glyph','surprise','known words','parts']:
  def score(k,i):
   x=q[i]['z'][k]['all']
   if name=='profile':return profile(x,goal)[2]
   if name in ['eva','glyph']:return abs(x[name]-goal[name])
   j=NAMES.index(name)
   return abs(rd('f16_'+('priorB' if k=='first' else 'equal53eq')+'_'+str(i))[j]-m[j])
  out.append(dict(metric=name,**effect(*[np.array([score(k,i) for i in range(12)]) for k in ['first','equal53']])))
 write('bal_strict53',out)
def quick(stage,n):
 name=stage+'next'
 for i in range(n):
  path=Path('results/f16_'+name+'_'+str(i)+'.pkl')
  if not path.exists():
   b=loadj('scratch/'+name+str(i)+'.json')
   v=measure(cl(b),ref,None,i)
   if not path.exists():save('f16_'+name+'_'+str(i),v)
 voc(stage,n)
if __name__=='__main__':
 printed()
 if 'quick' in sys.argv:quick('newB',12)
 else:coverage();strict()
