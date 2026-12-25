"""Contrast-raised top (or bottom) strips only, many openings to a sheet. usage: FIRST_VERSO N OUT SHARE [bottom]"""
import sys; sys.path.insert(0,'/home/claude/stains/scripts'); from s3_strips import *
def one(i,share,bot,w=700):
    a=im(i); 
    if a is None: return np.zeros((60,w,3),np.uint8)
    h=int(a.shape[0]*share); s=a[-h:] if bot else a[:h]; b=boost(s); f=w/s.shape[1]; o=cv2.resize(b,(w,int(h*f)),interpolation=cv2.INTER_AREA); cv2.putText(o,lab[i][:14],(8,24),0,.75,(255,255,255),5); cv2.putText(o,lab[i][:14],(8,24),0,.75,(0,0,200),2); return o
if __name__=='__main__':
    i=lab.index(sys.argv[1]); n=int(sys.argv[2]); share=float(sys.argv[4]); bot=len(sys.argv)>5; R=[]
    for k in range(n):
        if i+2*k+1>=len(lab): break
        a,b=one(i+2*k,share,bot),one(i+2*k+1,share,bot); H=max(a.shape[0],b.shape[0]); a,b=[cv2.copyMakeBorder(x,0,H-x.shape[0],0,0,cv2.BORDER_CONSTANT) for x in(a,b)]; R+=[np.hstack([a,np.full((H,6,3),60,np.uint8),b]),np.full((8,1406,3),60,np.uint8)]
    cv2.imwrite(sys.argv[3],np.vstack(R),[cv2.IMWRITE_JPEG_QUALITY,86])
