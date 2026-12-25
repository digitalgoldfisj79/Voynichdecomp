"""T136 bound, after the result: does the verdict hang on the unit, the 2 SD line, or the two measures learnt on the half the tables were counted on?"""
import json,numpy as np,sys; sys.path.insert(0,'/home/claude/fresh_20261223/scripts'); import t136_fair as F
D=json.load(open(F.B+'work/t136_manuscript.json')); m,s=np.array(D['m']),np.array(D['s']); V={k:np.array(v) for k,v in D['V'].items()}; N=['Naibbe published','Naibbe A recipe','Naibbe refitted']
def cmp(a,b,u=1,z=2,keep=None):
    A,Bb=V[a],V[b]; dA,dB=abs(A-m),abs(Bb-m); g=dB.mean(0)-dA.mean(0); sd=np.hypot(dA.std(0,ddof=1),dB.std(0,ddof=1)); v=np.where((g>=z*sd)&(g>=u*s),1,np.where((-g>=z*sd)&(-g>=u*s),-1,0)); v=v if keep is None else v[keep]; return int((v>0).sum()),int((v<0).sum())
for a in ('one sheet','nine sheets'):
    print(a)
    for lab,kw in [('as locked',{}),('unit x0',dict(u=0)),('unit x2',dict(u=2)),('unit x4',dict(u=4)),('3 SD',dict(z=3)),('without surprise and known words',dict(keep=[i for i in range(16) if i not in(0,7)]))]: print('  ',lab.ljust(34),' | '.join(f"{k} {w}-{l} {F.verdict(w,l)}" for k in N for w,l in [cmp(a,k,**kw)]))
print('mean over 16 of the distance in units (each capped at 20):',{k:round(float(np.minimum(abs(v-m).mean(0)/s,20).mean()),1) for k,v in V.items()})
for fam in range(4): print(F.FAM[4*fam].ljust(20),{k:round(float(np.minimum(abs(v-m).mean(0)/s,20)[4*fam:4*fam+4].mean()),1) for k,v in V.items()})
