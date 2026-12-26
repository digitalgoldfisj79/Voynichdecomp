from common import *
from branch.accelerate import task
from secondary import job
def score(t):
 a,i=t
 v=loadj(f'scratch/{a}{i}.json');save(a+str(i),v)
 task(t)
 job(('f16',a,i))
 job(('g25',a,i))
if __name__=='__main__':
 with mp.Pool(5) as pool:pool.map(score,[(a,i) for i in range(int(sys.argv[1])) for a in sys.argv[2:]],chunksize=1)
