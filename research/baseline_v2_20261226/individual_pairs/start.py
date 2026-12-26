from common import *
def store(stage,arms,n):
 for i in range(n):
  save(stage+str(i),loadj(f'scratch/{stage}{i}.json'))
  for arm in arms:save(arm+str(i),loadj(f'scratch/{arm}{i}.json'))
if __name__=='__main__':
 from branch.accelerate import task
 stage=sys.argv[1]
 arms,n={'ctrl':(['ref','first'],16),'fresh':(['next'],16),'repeat':(['again'],10),'spare':([],16)}[stage]
 store(stage,arms,n)
 if arms:
  with mp.Pool(6) as p:p.map(task,[(a,i) for i in range(n) for a in arms],chunksize=1)
