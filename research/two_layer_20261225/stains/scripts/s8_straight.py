"""Straighten the top strip of each leaf to its own top edge, gutter and outer edge. -> work/maps_topS.npz, maps_botS.npz, /tmp/straight.png"""
import cv2,json,re,numpy as np
from s5_like import P,plain,B,SHARE
GW,GH=150,48
def edges(L,h,w):
    """L: lightness, ink closed, recto view (gutter left). Top edge: in each column the lowest strong step from dark gap to parchment in the top part."""
    g=cv2.Sobel(cv2.GaussianBlur(L,(0,0),2.2),cv2.CV_32F,0,1,ksize=5); g/=max(1,np.percentile(np.abs(g),99.5)); T=int(.075*w); xs=np.arange(int(.12*w),int(.86*w),6); y=[]
    for x in xs:
        c=g[2:T,x]; k=np.where(c>.45)[0]; y.append(k.max()+2 if len(k) else np.nan)
    y=np.array(y,float); ok=~np.isnan(y); a=np.polyfit(xs[ok],y[ok],1)
    for _ in range(8):
        r=y-np.polyval(a,xs); k=ok&(np.abs(r)<max(6,1.5*np.nanmedian(np.abs(r[ok])))); a=np.polyfit(xs[k],y[k],2 if k.sum()>30 else 1)
    band=cv2.GaussianBlur(L,(0,0),2.2)[int(.55*h):]; p=np.median(band,0); s=np.gradient(cv2.GaussianBlur(p[None],(0,0),2)[0]); lo=slice(0,int(.13*w)); gx=int(np.argmax(s[lo])); q=s[int(.80*w):int(.985*w)]; ox=int(.80*w)+int(np.argmin(q)); return a,gx,ox
def one(p,bottom):
    a=cv2.imread(B+f"ext_yale/img/{p['i']:03d}.jpg"); H,w=a.shape[:2]; h=int(H*SHARE); s=a[-h:][::-1] if bottom else a[:h]; s=s[:,::-1] if p['label'].endswith('v') else s; s=np.ascontiguousarray(s)
    c=cv2.morphologyEx(s,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(13,13))); l=cv2.cvtColor(cv2.GaussianBlur(c,(0,0),3),cv2.COLOR_BGR2LAB).astype(np.float32); L,A,Bb=[l[...,k].copy() for k in range(3)]; t,gx,ox=edges(L,h,w)
    if ox-gx<.7*w: gx,ox=int(.05*w),int(.93*w)
    X=np.linspace(gx+4,ox-4,GW*2,dtype=np.float32); D=np.linspace(4,.135*w*1.3,GH*2,dtype=np.float32); mx=np.repeat(X[None],GH*2,0); my=np.polyval(t,X)[None].astype(np.float32)+D[:,None]; R=[cv2.remap(z,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE) for z in(L,A,Bb)]; L,A,Bb=R
    low=slice(int(GH*2*.62),None); ref=L[low]>130; m=lambda z:np.median(z[low][ref]) if ref.sum()>50 else np.median(z); L0,A0,B0=m(L),m(A),m(Bb); d=(L0-L)+.6*(Bb-B0); paint=(L<L0-52)|(A<A0-9)|(A>A0+13)|(Bb<B0-9); paint=cv2.dilate(paint.astype(np.uint8),np.ones((5,5)))>0; ok=(~paint).astype(np.float32)
    DD=cv2.resize(d*ok,(GW,GH),interpolation=cv2.INTER_AREA); K=cv2.resize(ok,(GW,GH),interpolation=cv2.INTER_AREA); return np.where(K>.4,DD/np.maximum(K,.01),0).astype(np.float32),K>.4
if __name__=='__main__':
    q=[p for p in P if plain(p['label'])]
    for n,b in(('topS',False),('botS',True)):
        M=[one(p,b) for p in q]; np.savez_compressed(B+f'work/maps_{n}.npz',D=np.array([m[0] for m in M]),K=np.array([m[1] for m in M]),lab=np.array([p['label'] for p in q]))
        if not b:
            T=[]
            for (D,K),p in zip(M,q):
                if 5<=int(p['label'][:-1])<=52 or int(p['label'][:-1])>=93: t=np.where(K,np.clip(D*6+50,0,255),0).astype(np.uint8); t=cv2.resize(t,(300,96)); cv2.putText(t,p['label'],(4,16),0,.5,255,1); T.append(t)
            T+=[np.zeros_like(T[0])]*(-len(T)%6); cv2.imwrite('/tmp/straight.png',np.vstack([np.hstack(T[i:i+6]) for i in range(0,len(T),6)]))
