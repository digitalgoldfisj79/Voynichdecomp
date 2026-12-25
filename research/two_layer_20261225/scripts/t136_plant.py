"""T136: three page measures have nothing to find in German poured on to foreign lines. Plant what they look for in the Gart, at three strengths, and see that they answer. python3 t136_plant.py"""
import sys; sys.argv=['x','GART 1487 full']; sys.path.insert(0,'/home/claude/fresh_20261223/scripts'); import t136_phase1 as P, t136_fair as F, random
def plant(d,seed):
    R=random.Random(seed); o=[]
    for k,s in enumerate(P.book):
        q=[]; pa=F.SIDES[k]['para']
        for y,l in enumerate(s):
            l=l[:]
            if pa[y] or (y and False): l=[w.replace('t','p').replace('k','f') if R.random()<d else w for w in l]           # first lines: other letters
            if len(l)>2 and R.random()<d: i=max(range(len(l)),key=lambda j:len(l[j])); l[0],l[i]=l[i],l[0]                # first word the longest
            if len(l)>9: l=[w[:3] if R.random()<d else w for w in l]                                                     # full lines: shorter words
            q.append(l)
        o.append(q)
    return o
s=F.unit(P.book,P.ref)
for d in (0,.1,.3,1): v=F.measure(plant(d,1),P.ref); print('strength',d,{F.NAMES[j]:(round(v[j],4),f'{(v[j]-F.measure(P.book,P.ref)[j])/s[j]:+.1f} units') for j in (12,13,15)})
