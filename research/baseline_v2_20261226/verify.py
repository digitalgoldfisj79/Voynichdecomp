from common import *
from collections import Counter
def verify():
 patch=loadj('branch/printed_rows.json');rows=[]
 assert list(patch)==sections
 for s in sections:
  raw=loadj('work/t122_'+s+'_R4.json')
  assert len(raw['halves'])==len(patch[s])==2
  for i,h in enumerate(raw['halves']):
   diff=patch[s][i]
   assert all(re.fullmatch('(y|other)\\|[aeoy]',key) and key in h['fronts'] for key in diff)
   for k in 'aeoy':
    keys=['y|'+k,'other|'+k]
    if not any(a in diff for a in keys):continue
    old=[[v or '-' for v in h['fronts'][a]] for a in keys]
    new=[diff.get(a,b) for a,b in zip(keys,old)]
    assert all(len(row)==18 for row in old+new) and Counter(sum(old,[]))==Counter(sum(new,[]))
    for j,a in enumerate(keys):
     changes=sum(x!=y for x,y in zip(old[j],new[j]));assert changes<=4
     rows.append(dict(section=s,half=i,row=a,changed=changes))
 write('v2_print',rows)
 assert book('ms',0)==[p['pg'] for p in layout]
 for j in range(10):
  for a in ['baseline','candidate']:
   assert list(rd(f'm42_{a}_{j}'))==list(parts)
 for stage,n in [('full',10),('sync',20),('reserve',20)]:
  for i in range(n):
   d=rd(stage+'summary'+str(i))
   for a,x in d.items():
    r=x['all']
    assert r['n']+r['joined']==r['attempts']
    assert r['dice']>=2*r['attempts']+r['second']
    if stage!='reserve' and a in ('old','v2'):
     b=book((stage+a) if stage=='sync' else ('baseline' if a=='old' else 'candidate'),i)
     assert len(b)==len(layout)
     assert [[len(l) for l in p] for p in b]==[[l[1] for l in t['ls']] for t in layout]
 print('Verified print inventory, layout and event counts.')
if __name__=='__main__':verify()
