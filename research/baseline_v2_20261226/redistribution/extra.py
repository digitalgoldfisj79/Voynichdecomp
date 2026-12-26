from common import *
from secondary import job
def score(i):
 z=loadj('scratch/equal53stat'+str(i)+'.json')
 assert z['z']['first']==loadj('scratch/newB'+str(i)+'.json')['first']
 assert book('priorB',i)==loadj('scratch/firsteq'+str(i)+'.json')
 save('bal_more'+str(i),z)
 save('equal53eq'+str(i),loadj('scratch/equal53eq'+str(i)+'.json'))
 job(('f16','equal53eq',i))
if __name__=='__main__':
 with mp.Pool(2) as p:p.map(score,range(12))
