"""T138 bounding check: score every book the way the manuscript was scored (inside the middle 95% of the other 999, on 41 measures). -> T138_bound.csv"""
import csv,json,collections,numpy as np
B='/home/claude/fresh_20261223/'; R=list(csv.reader(open(B+'T138_books.csv'))); A=np.array([[float(x) for x in r[6:]] for r in R[1:]]); M=list(csv.reader(open(B+'T138_measures.csv')))[1:]; ms=np.array([float(r[2]) for r in M]); assert A.shape==(1000,41)
def inside(v,ref): lo,hi=np.percentile(ref,[2.5,97.5],axis=0); return ((v>=lo)&(v<=hi))
n=np.array([inside(A[i],np.delete(A,i,0)).sum() for i in range(1000)]); m=inside(ms,A); print('single books inside: lowest',n.min(),'middle',np.median(n),'highest',n.max(),'| manuscript',m.sum(),'(first 25:',m[:25].sum(),'last 16:',m[25:].sum(),')')
whole=((ms>=A.min(0))&(ms<=A.max(0))).sum(); w=[((A[i]>=np.delete(A,i,0).min(0))&(A[i]<=np.delete(A,i,0).max(0))).sum() for i in range(1000)]; print('inside the whole range: manuscript',whole,'| single books lowest',min(w),'middle',np.median(w))
csv.writer(open(B+'T138_bound.csv','w')).writerows([['measures of 41 inside the middle 95% of the rest','books']]+[[k,v] for k,v in sorted(collections.Counter(n.tolist()).items())]+[['the manuscript',int(m.sum())]]); json.dump([int(n.min()),int(np.median(n)),int(n.max())],open(B+'work/t138/bound.json','w'))
