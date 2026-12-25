"""Figures for the eye. pairs: rows of leaves, all turned to the recto view (gutter left, outer edge right)"""
import cv2,sys,numpy as np; sys.path.insert(0,'/home/claude/stains/scripts'); from s3_strips import P,lab,im,boost,B
F=cv2.FONT_HERSHEY_SIMPLEX
def tile(l,w=520,share=.17,x=(.0,1.),enh=True,sub=''):
    a=im(lab.index(l)); s=a[:int(a.shape[0]*share)]; b=boost(s) if enh else s; b=b[:,::-1] if l.endswith('v') else b; W=b.shape[1]; b=b[:,int(x[0]*W):int(x[1]*W)]; f=w/b.shape[1]; o=cv2.resize(np.ascontiguousarray(b),(w,int(b.shape[0]*f)),interpolation=cv2.INTER_AREA); t='f'+l+sub; cv2.putText(o,t,(8,26),F,.8,(255,255,255),5,cv2.LINE_AA); cv2.putText(o,t,(8,26),F,.8,(20,20,150),2,cv2.LINE_AA); return o
def row(ts):
    H=max(t.shape[0] for t in ts); return np.hstack([np.hstack([cv2.copyMakeBorder(t,0,H-t.shape[0],0,0,cv2.BORDER_CONSTANT,value=(30,30,30)),np.full((H,6,3),255,np.uint8)]) for t in ts])
def head(txt,w,h=44): o=np.full((h,w,3),255,np.uint8); cv2.putText(o,txt,(10,h-14),F,.8,(30,30,30),2,cv2.LINE_AA); return o
def stack(R):
    w=max(r.shape[1] for r in R); return np.vstack([cv2.copyMakeBorder(r,0,6,0,w-r.shape[1],cv2.BORDER_CONSTANT,value=(255,255,255)) for r in R])
if __name__=='__main__':
    # A: the back stain; two leaves of one sheet, and today's neighbours
    R=[]
    for a,b in((104,115),(105,114),(106,113)): R+=[head(f'One sheet: f{a} and f{b}',1578),row([tile(f'{a}r'),tile(f'{b}r')]),head(f'Neighbours today: f{a}v facing f{a+1}r, and f{b-1}v facing f{b}r',1578),row([tile(f'{a}v'),tile(f'{a+1}r')]),row([tile(f'{b-1}v'),tile(f'{b}r')])]
    cv2.imwrite('/tmp/A.jpg',stack(R),[cv2.IMWRITE_JPEG_QUALITY,88])
    # B: Davis's break
    R=[head('f31v to f34r, one after another, all turned to the recto view',1578)]+[row([tile(x,780,.15,(.4,1.)) for x in q]) for q in(('31v','32r'),('32v','33r'),('33v','34r'))]+[head('the same, plain colour',1578)]+[row([tile(x,780,.15,(.4,1.),False) for x in q]) for q in(('31v','32r'),('32v','33r'),('33v','34r'))]
    cv2.imwrite('/tmp/B.jpg',stack(R),[cv2.IMWRITE_JPEG_QUALITY,90])
    # C: front stain, sheets
    R=[]
    for a,b in((9,16),(17,24),(25,32),(33,40),(41,48)): R+=[head(f'Sheet f{a} + f{b}   |   today: f{a}v facing f{a+1}r   |   today: f{b-1}v facing f{b}r',2200),row([tile(f'{a}r',360),tile(f'{b}r',360),tile(f'{a}v',360),tile(f'{a+1}r',360),tile(f'{b-1}v',360),tile(f'{b}r',360)])]
    cv2.imwrite('/tmp/C.jpg',stack(R),[cv2.IMWRITE_JPEG_QUALITY,88])
