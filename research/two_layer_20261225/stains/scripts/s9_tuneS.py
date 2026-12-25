"""T142 repair: choose the comparison on front against back of one leaf only (even leaves), check on odd leaves"""
import warnings; warnings.filterwarnings('ignore'); import numpy as np,cv2,itertools,pickle,json
from multiprocessing import Pool
cv2.setNumThreads(1); B='/home/claude/stains/'
class Maps:
    def __init__(s,n,mode,base,win):
        z=np.load(B+f'work/maps_{n}.npz'); D=z['D'].astype(np.float32); K=z['K']; s.lab=[str(x) for x in z['lab']]; s.ix={l:i for i,l in enumerate(s.lab)}; s.win=win
        if base: c=[i for i,l in enumerate(s.lab) if int(l[:-1]) in list(range(53,59))+list(range(75,85))]; m=np.nan_to_num(np.nanmedian(np.array([np.where(K[i],D[i],np.nan) for i in c]),0)); D=D-m
        F=[]
        for d,k in zip(D,K):
            d=np.where(k,d,0); 
            if mode=='clip': d=np.clip(d,0,14)
            if mode=='outline': g=cv2.GaussianBlur(np.clip(d,-4,18),(0,0),1.6); d=cv2.Laplacian(g,cv2.CV_32F,ksize=3)
            if mode=='blur': d=cv2.GaussianBlur(np.clip(d,0,16),(0,0),2.5)
            if mode=='slope': g=cv2.GaussianBlur(np.clip(d,-4,18),(0,0),1.3); d=np.dstack([cv2.Sobel(g,cv2.CV_32F,1,0),cv2.Sobel(g,cv2.CV_32F,0,1)])
            F.append(d if d.ndim==3 else d[...,None])
        s.F=F; s.K=[cv2.erode(k.astype(np.uint8),np.ones((3,3)))>0 for k in K]
    def like(s,a,b,sx=12,sy=5):
        """masked, centred correlation by OpenCV over every small shift; paint in either page is filled with that page's middle value"""
        i,j=s.ix[a],s.ix[b]; X0,X1,Y0,Y1=s.win; y0,x0=max(0,Y0-sy),max(0,X0-sx); I=s.F[j][y0:Y1+sy,x0:X1+sx].copy(); kI=s.K[j][y0:Y1+sy,x0:X1+sx]; t=s.F[i][Y0:Y1,X0:X1].copy(); kt=s.K[i][Y0:Y1,X0:X1]
        if kt.mean()<.45 or kI.mean()<.45: return -1.
        I[~kI]=np.median(I[kI],0); t[~kt]=np.median(t[kt],0); m=kt.astype(np.float32); m=np.dstack([m]*t.shape[2]) if t.shape[2]>1 else m
        r=cv2.matchTemplate(np.ascontiguousarray(I.squeeze() if I.shape[2]==1 else np.dstack([I,I[...,:1]*0])),np.ascontiguousarray(t.squeeze() if t.shape[2]==1 else np.dstack([t,t[...,:1]*0])),cv2.TM_CCOEFF_NORMED,mask=(m if m.ndim==2 else np.dstack([m,m[...,:1]]))); return float(np.nanmax(np.where(np.isfinite(r)&(np.abs(r)<=1.001),r,-1)))
WIN={'wide':(10,134,6,40),'outer':(55,130,6,38),'outer deep':(60,126,5,42)}
def job(a):
    mode,base,w=a; M=Maps('topS',mode,base,WIN[w]); le=[l for l in range(6,52) if f'{l}r' in M.ix]; r={}
    for a_ in le: v=[M.like(f'{a_}r',f'{b}v') for b in le]; r[a_]=1+sum(x>v[le.index(a_)]+1e-12 for x in v)
    return a,r
if __name__=='__main__':
    A=[(m,b,w) for m in('plain','clip','outline','blur','slope') for b in(0,1) for w in WIN]
    with Pool(2) as p: R=p.map(job,A,chunksize=1)
    T=[]
    for a,r in R: e=[v for k,v in r.items() if k%2==0]; T.append((sum(x<=3 for x in e)/len(e),sum(x==1 for x in e)/len(e),a,r))
    T.sort(key=lambda t:(-t[0],-t[1])); 
    for t in T[:8]: print('even leaves: own back in best 3 %.2f, best %.2f'%t[:2],t[2])
    b=T[0]; o=[v for k,v in b[3].items() if k%2]; print('CHOSEN',b[2],'| odd leaves: own back in best 3 %d of %d, best %d'%(sum(x<=3 for x in o),len(o),sum(x==1 for x in o))); json.dump(b[2],open(B+'work/chosenS.json','w'))
