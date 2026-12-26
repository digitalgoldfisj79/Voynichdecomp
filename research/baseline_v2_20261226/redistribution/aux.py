from common import *
from secondary import job
def aux(t):
 a,i=t
 save(a+str(i),loadj(f'scratch/{a}{i}.json'))
 job(('f16',a,i))
if __name__=='__main__':
 with mp.Pool(2) as p:p.map(aux,[(a,i) for i in range(12) for a in ['newBoracle','newBfrom53','newBsham']],chunksize=1)
