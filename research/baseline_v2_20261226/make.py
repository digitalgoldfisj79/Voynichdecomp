from common import *
from branch.design import read
def extract(stage,n):
 for i in range(n):
  save(stage+'summary'+str(i),read(stage+str(i)))
  if stage=='reserve':continue
  for a in ['old','v2']:
   v=read(stage+a+str(i))
   if stage=='full' and a=='old':assert v==book('baseline',i)
   else:save(('candidate' if stage=='full' else stage+a)+str(i),v)
if __name__=='__main__':
 stage=sys.argv[1];extract(stage,10 if stage=='full' else 20)
