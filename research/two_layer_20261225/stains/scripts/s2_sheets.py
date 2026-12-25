"""Contact sheets of the top part of facing pages, plain and with ink taken out and contrast raised. usage: FIRST LAST TOPSHARE OUT"""
import cv2,json,sys,numpy as np
B='/home/claude/stains/'; P=json.load(open(B+'work/pages.json')); L={p['label']:p for p in P}
def load(p): return cv2.imread(B+f"ext_yale/img/{p['i']:03d}.jpg")
def page_mask(im):
    g=cv2.cvtColor(im,cv2.COLOR_BGR2HSV); return None
def enhance(im):
    k=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(19,19)); c=cv2.morphologyEx(im,cv2.MORPH_CLOSE,k); c=cv2.medianBlur(c,15); l=cv2.cvtColor(c,cv2.COLOR_BGR2LAB).astype(np.float32); v=l[...,0]; m=np.percentile(v,60); v=np.clip((v-m)*4+185,0,255); b=np.clip((l[...,2]-np.median(l[...,2]))*3+128,0,255); o=cv2.cvtColor(np.dstack([v,np.full_like(v,128),b]).astype(np.uint8),cv2.COLOR_LAB2BGR); return o
def strip(im,share): h=int(im.shape[0]*share); return im[:h]
def sheet(labels,share,out,w=430,cols=4):
    T=[]
    for a in labels:
        p=L.get(a)
        if p is None: T.append(np.full((10,w,3),0,np.uint8)); continue
        im=load(p)
        if im is None: continue
        s=strip(im,share); e=enhance(s); f=w/s.shape[1]; h=int(s.shape[0]*f); q=np.vstack([cv2.resize(s,(w,h),interpolation=cv2.INTER_AREA),cv2.resize(e,(w,h),interpolation=cv2.INTER_AREA)]); cv2.putText(q,a,(8,26),0,.8,(255,255,255),4); cv2.putText(q,a,(8,26),0,.8,(0,0,200),2); T.append(q)
    R=[]
    for i in range(0,len(T),cols):
        r=T[i:i+cols]; H=max(x.shape[0] for x in r); r=[cv2.copyMakeBorder(x,0,H-x.shape[0],0,6,cv2.BORDER_CONSTANT,value=(40,40,40)) for x in r]; r+=[np.full_like(r[0],40)]*(cols-len(r)); R.append(np.hstack(r)); R.append(np.full((8,R[-1].shape[1],3),40,np.uint8))
    cv2.imwrite(out,np.vstack(R),[cv2.IMWRITE_JPEG_QUALITY,88])
if __name__=='__main__':
    la=[p['label'] for p in P]; a,b=la.index(sys.argv[1]),la.index(sys.argv[2]); sheet(la[a:b+1],float(sys.argv[3]),sys.argv[4])
