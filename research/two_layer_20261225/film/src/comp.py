"""Lay the real sheet, book and table into the stills: old marks lifted off, then the real ones multiplied on, in perspective."""
import cv2,numpy as np,sys
sys.path.insert(0,'/home/claude/film/engine'); S='/home/claude/film/src/'; O='/home/claude/film/work/'
P=cv2.imread(O+'sheet_parch.png').astype(np.float32); Wr=np.clip(cv2.imread(O+'sheet_written.png').astype(np.float32)/P,0,1); tx=cv2.imread(O+'sheet_text.png',0).astype(np.float32)/255; Bl=1-cv2.imread(O+'sheet_ink.png',0).astype(np.float32)[...,None]/255*.95*(1-np.array([.30,.40,.52],np.float32)); fold=int(np.load(O+'fold.npy'))
def rat(f,s=61): a=cv2.imread(f).astype(np.float32); b=cv2.morphologyEx(cv2.resize(a,None,fx=.25,fy=.25,interpolation=cv2.INTER_AREA),cv2.MORPH_CLOSE,np.ones((15,15),np.uint8)); b=cv2.GaussianBlur(b,(0,0),12); return np.clip(a/cv2.resize(b,a.shape[1::-1]),0,1)
Bk=rat(O+'book.png'); Tb=rat(O+'table.png')
def clean(im,poly,keep=None,th=9,k=15,er=9):
    """lift thin dark marks inside the polygon"""
    m=np.zeros(im.shape[:2],np.uint8); cv2.fillPoly(m,[np.int32(poly)],255); m=cv2.erode(m,np.ones((2*er+1,2*er+1),np.uint8))
    if keep is not None:
        for q in keep: cv2.fillPoly(m,[np.int32(q)],0)
    g=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY); bh=cv2.morphologyEx(g,cv2.MORPH_BLACKHAT,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(k,k))); d=cv2.dilate(((bh>th)&(m>0)).astype(np.uint8)*255,np.ones((3,3),np.uint8)); out=cv2.inpaint(im,d,4,cv2.INPAINT_TELEA); n=np.random.default_rng(1).normal(size=g.shape).astype(np.float32); n=cv2.GaussianBlur(n,(0,0),.8)*3.2; w=cv2.GaussianBlur(d.astype(np.float32)/255,(0,0),1)[...,None]; return np.clip(out+n[...,None]*w,0,255).astype(np.uint8)
def lay(im,R,quad,flip=False,k=1.,blur=0,mask=None):
    """multiply ratio picture R onto the quad (TL,TR,BR,BL in the picture's own reading direction)"""
    h,w=R.shape[:2]; q=np.float32(quad); sc=max(np.hypot(*(q[1]-q[0])),np.hypot(*(q[2]-q[3])))/w*2.; r=cv2.resize(R,None,fx=min(1,sc),fy=min(1,sc),interpolation=cv2.INTER_AREA); h,w=r.shape[:2]; H=cv2.getPerspectiveTransform(np.float32([[0,0],[w,0],[w,h],[0,h]]),q)
    big=cv2.warpPerspective(r,np.diag([2.,2.,1.])@H,(im.shape[1]*2,im.shape[0]*2),flags=cv2.INTER_AREA,borderValue=(1,1,1)); a=cv2.resize(big,im.shape[1::-1],interpolation=cv2.INTER_AREA)
    if blur: a=cv2.GaussianBlur(a,(0,0),blur)
    a=1-(1-a)*k
    if mask is not None: a=1-(1-a)*mask[...,None]
    return np.clip(im.astype(np.float32)*a,0,255).astype(np.uint8)
def skin(im,poly):
    """1 where the hand is not"""
    m=np.zeros(im.shape[:2],np.uint8); cv2.fillPoly(m,[np.int32(poly)],255); return 1-cv2.GaussianBlur(m,(0,0),1.2).astype(np.float32)/255
