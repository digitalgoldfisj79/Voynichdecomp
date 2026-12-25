"""Top strips of facing pages (verso left, recto right), colour contrast raised. usage: FIRST_VERSO N OUT [share] [bottom]"""
import cv2,json,sys,numpy as np
B='/home/claude/stains/'; P=json.load(open(B+'work/pages.json')); lab=[p['label'] for p in P]
def im(i): return cv2.imread(B+f"ext_yale/img/{i:03d}.jpg")
def boost(s):
    c=cv2.morphologyEx(s,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(9,9))); c=cv2.GaussianBlur(c,(0,0),3); l=cv2.cvtColor(c,cv2.COLOR_BGR2LAB).astype(np.float32); m=l[...,0]>120; 
    if m.sum()<1000: return s
    q=np.percentile(l[...,0][m],70); l[...,0]=np.clip((l[...,0]-q)*2.6+205,0,255)
    for k in(1,2): l[...,k]=np.clip((l[...,k]-np.median(l[...,k][m]))*2.6+128+(4 if k==1 else 8),0,255)
    return cv2.cvtColor(l.astype(np.uint8),cv2.COLOR_LAB2BGR)
def strip(i,share,bottom,w):
    a=im(i); h=int(a.shape[0]*share); s=a[-h:] if bottom else a[:h]; b=boost(s); f=w/s.shape[1]; o=np.vstack([cv2.resize(x,(w,int(h*f)),interpolation=cv2.INTER_AREA) for x in(s,b)]); cv2.putText(o,lab[i],(8,30),0,.9,(255,255,255),5); cv2.putText(o,lab[i],(8,30),0,.9,(0,0,200),2); return o
if __name__=='__main__':
    i=lab.index(sys.argv[1]); n=int(sys.argv[2]); share=float(sys.argv[4]) if len(sys.argv)>4 else .2; bot=len(sys.argv)>5; R=[]
    for k in range(n):
        a,b=strip(i+2*k,share,bot,800),strip(i+2*k+1,share,bot,800); H=max(a.shape[0],b.shape[0]); a,b=[cv2.copyMakeBorder(x,0,H-x.shape[0],0,0,cv2.BORDER_CONSTANT) for x in(a,b)]; R+= [np.hstack([a,b]),np.full((10,1600,3),60,np.uint8)]
    cv2.imwrite(sys.argv[3],np.vstack(R),[cv2.IMWRITE_JPEG_QUALITY,88])
