import cv2,glob,numpy as np,sys
O=['room','others','over','book','table','dice','write','across','rules','desk','hand','paint','back','stats','end']; F=[f for n in O for f in sorted(glob.glob(f'/home/claude/film/work/still_{n}_*.jpg'))]
c=[]
for f in F: a=cv2.resize(cv2.imread(f),(640,360),interpolation=cv2.INTER_AREA); cv2.putText(a,f.split('still_')[1][:-4],(6,16),0,.5,(0,255,255),1); c.append(a)
while len(c)%3: c.append(np.zeros_like(c[0]))
R=[np.hstack(c[i:i+3]) for i in range(0,len(c),3)]; h=(len(R)+1)//2; cv2.imwrite('/tmp/cs1.jpg',np.vstack(R[:h]),[1,88]); cv2.imwrite('/tmp/cs2.jpg',np.vstack(R[h:]),[1,88])
