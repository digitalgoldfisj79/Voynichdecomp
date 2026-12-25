"""The bifolium 26v + 31r as it might have looked on the desk: new parchment, the real plants from Yale's scans split into ink outline and paint. No text here. Writes work/sheet_*.png"""
import cv2,numpy as np
S='/home/claude/film/src/'; O='/home/claude/film/work/'
rng=np.random.default_rng(26)
def nz(h,w,s,seed): r=np.random.default_rng(seed).normal(size=(max(2,int(h/s)+3),max(2,int(w/s)+3))).astype(np.float32); return cv2.resize(r,(w,h),interpolation=cv2.INTER_CUBIC)
PG={'L':('1006125',485,150,2310-20,3480),'R':('1006134',80,150,2400,3480)}
def plant(side):
    f,x0,y0,w,h=PG[side]; im=cv2.imread(S+f+'.jpg').astype(np.float32); im=im[y0:y0+h,x0:x0+w]; H,W=im.shape[:2]
    if H<h: im=np.vstack([im,np.repeat(im[-1:],h-H,0)]); H=h
    yy,xx=np.mgrid[0:H,0:W]; X,Y=xx+x0,yy+y0
    if side=='L': keep=(Y>1185)&((X<1330)|(X>1545))|((X>=1545)&(Y>1068))|((X>=1330)&(Y>1262)); keep&=(Y<3640)&(X>492)&(X<2760)
    else: keep=((X>1560)&(Y>470)&(Y<760))|((X>1800)&(Y>=740)&(Y<1010))|((X>1740)&(Y>=1000)&(Y<1200))|((X>1130)&(Y>1165)); keep&=~((X>2180)&(Y<480)); keep&=~((X<1634)&(Y<632)); keep&=(Y<3655)&(X<2425)&(X>95); keep|=(X>1010)&(X<=1130)&(Y>2300)&(Y<2720); keep|=(X<=1130)&(Y>2700)&(X>95)&(Y<3655)
    keep=cv2.GaussianBlur(keep.astype(np.float32),(0,0),5)
    g=im.min(2); sat=im.max(2)-im.min(2); lum=cv2.cvtColor(np.clip(im,0,255).astype(np.uint8),cv2.COLOR_BGR2GRAY).astype(np.float32)
    base=cv2.morphologyEx(cv2.GaussianBlur(lum,(0,0),2),cv2.MORPH_CLOSE,np.ones((61,61),np.uint8)); drawn=((base-lum)>16)|(sat>62); drawn=cv2.dilate(drawn.astype(np.uint8),np.ones((9,9),np.uint8)); m=(1-drawn).astype(np.float32); num=cv2.GaussianBlur(im*m[...,None],(0,0),55); den=cv2.GaussianBlur(m,(0,0),55)[...,None]+1e-3; bg=num/den; bg=np.where(den>.03,bg,np.median(im[m>0],0))
    R=np.clip(im/np.maximum(bg,1),0,1.05); st=np.abs(1-R).max(2); st=cv2.GaussianBlur(st,(0,0),1.); k=np.clip((st-.10)/.12,0,1)
    if side=='L':   # blue-green offsets from facing leaves came later: keep only strong colour
        off=(R[...,2]<R[...,1]-.02)&(st<.30); k=np.where(off,k*np.clip((st-.22)/.08,0,1),k)
    green=(R[...,1]>R[...,2]+.05)
    if side=='L': k=np.where((Y<1290)&(X<1330)&~green,0,k)
    else: k=np.where((Y<1235)&(X<1760)&(Y>1100)&~green,0,k); red=R[...,2]-R[...,0]>.14; k=np.where((X>2230)&(Y>2650)&~cv2.dilate((red&(st>.3)).astype(np.uint8),np.ones((9,9),np.uint8)).astype(bool),0,k); k=np.where((X<760)&(Y<3150)&~(red&(st>.25)),0,k)
    if side=='R':
        k=np.where((X<1330)&(Y<1400)&~green,0,k); g2=cv2.dilate((green&(st>.25)).astype(np.uint8),np.ones((15,15),np.uint8)).astype(bool); r2=cv2.dilate((red&(st>.3)).astype(np.uint8),np.ones((9,9),np.uint8)).astype(bool); k=np.where((X>2060)&(Y>2230)&~r2,0,k); k=np.where((X<1240)&(Y>2300)&(Y<2720)&~(g2|r2),0,k)
    else: k=np.where((np.hypot(X-1083,Y-1705)<46),0,k)
    k=k*keep; k=cv2.GaussianBlur(k,(0,0),.8)[...,None]; paint=1-(1-R)*k
    Rl=paint.mean(2); cl=cv2.morphologyEx(cv2.GaussianBlur(Rl,(0,0),1.2),cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(21,21))); line=np.clip((cl-Rl)/np.maximum(cl,.05),0,1)
    pm=((paint.max(2)-paint.min(2))>.16).astype(np.uint8); pm=cv2.morphologyEx(pm,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(13,13))); pm=cv2.morphologyEx(pm,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(9,9))); inside=cv2.GaussianBlur(pm.astype(np.float32),(0,0),4)
    free=np.clip((line-.055)/.17,0,1)*(1-inside); held=np.clip((line-.20)/.22,0,1)*inside
    def big(m,t,a): n,lab,stt,_=cv2.connectedComponentsWithStats((m>t).astype(np.uint8),connectivity=8); ok=stt[:,4]>a; ok[0]=False; return m*cv2.GaussianBlur(ok[lab].astype(np.float32),(0,0),1.)
    free=big(free,.12,110); held=big(held,.3,150)*.85
    cont=np.zeros((H,W),np.uint8); cs,hi=cv2.findContours(pm,cv2.RETR_CCOMP,cv2.CHAIN_APPROX_NONE); g_=np.random.default_rng(5)
    for c in cs:
        if len(c)<90: continue
        q=c[:,0].astype(np.float32); n=len(q); K=np.exp(-.5*(np.arange(-9,10)/3.6)**2); K/=K.sum(); q=np.c_[np.convolve(np.r_[q[-9:,0],q[:,0],q[:9,0]],K,'valid'),np.convolve(np.r_[q[-9:,1],q[:,1],q[:9,1]],K,'valid')]
        wv=2.6+1.0*np.interp(np.arange(n),np.linspace(0,n,max(4,n//70)),g_.random(max(4,n//70)))
        for i in range(0,n,2): j=(i+2)%n; cv2.line(cont,(int(q[i,0]*16),int(q[i,1]*16)),(int(q[j,0]*16),int(q[j,1]*16)),215,int(round(wv[i])),cv2.LINE_AA,4)
    ink=np.maximum.reduce([free,held,cv2.GaussianBlur(cont.astype(np.float32)/255,(0,0),.7)*np.clip(keep,0,1)])
    return paint,ink
def parchment(H,W,seed=1,base=(196,216,229)):
    a=np.ones((H,W,3),np.float32)*np.array(base,np.float32); lo=nz(H,W,520,seed)*2.6+nz(H,W,170,seed+1)*1.7+nz(H,W,46,seed+2)*1.2; warm=nz(H,W,380,seed+3); a+=lo[...,None]; a+=warm[...,None]*np.array([-2.4,-.5,.9],np.float32)
    bump=nz(H,W,3.2,seed+4)*.8+nz(H,W,7,seed+5)*.9+nz(H,W,1.5,seed+6)*.5; gx=cv2.Sobel(bump,cv2.CV_32F,1,0,ksize=3); gy=cv2.Sobel(bump,cv2.CV_32F,0,1,ksize=3); a+=((gx+gy)*.95)[...,None]
    pores=(np.random.default_rng(seed+7).random((H//2,W//2))>.9988).astype(np.float32); pores=cv2.resize(cv2.GaussianBlur(pores,(0,0),1.),(W,H))*np.clip(nz(H,W,300,seed+8)+.3,0,1); a-=pores[...,None]*np.array([70,60,46],np.float32); return a
if __name__=='__main__':
    (pl,il),(pr,ir)=plant('L'),plant('R'); wl=pl.shape[1]; paint=np.hstack([pl,pr]); ink=np.hstack([il,ir]); H,W=ink.shape; print(H,W,'fold at',wl)
    P=parchment(H,W); x=np.arange(W)-wl; fold=np.exp(-(x/9.)**2)*9+np.exp(-(x/70.)**2)*4; P-=fold[None,:,None]; P+= (np.exp(-((x-16)/10.)**2)*6)[None,:,None]
    edge=np.minimum.reduce([np.arange(H)[:,None]+nz(H,W,130,31)*5+nz(H,W,24,32)*1.2,H-1-np.arange(H)[:,None]+nz(H,W,150,33)*5+nz(H,W,24,34)*1.2,np.arange(W)[None]+nz(H,W,140,35)*5+nz(H,W,24,36)*1.2,W-1-np.arange(W)[None]+nz(H,W,160,37)*5+nz(H,W,24,38)*1.2])-10
    P-=(np.exp(-np.clip(edge,0,None)/26)*16)[...,None]*np.array([1.2,1,.8],np.float32); al=np.clip(edge/1.6+.5,0,1)
    cv2.imwrite(O+'sheet_parch.png',np.clip(P,0,255).astype(np.uint8)); cv2.imwrite(O+'sheet_alpha.png',(al*255).astype(np.uint8)); cv2.imwrite(O+'sheet_paint.png',np.clip(paint*240,0,255).astype(np.uint8)); cv2.imwrite(O+'sheet_ink.png',(ink*255).astype(np.uint8)); np.save(O+'fold.npy',wl)
    col=np.array([.30,.40,.52],np.float32); I=P*(1-ink[...,None]*(1-col)); cv2.imwrite('/tmp/s_ink.jpg',cv2.resize(np.clip(I,0,255).astype(np.uint8),None,fx=.36,fy=.36,interpolation=cv2.INTER_AREA)); cv2.imwrite('/tmp/s_paint.jpg',cv2.resize(np.clip(P*paint,0,255).astype(np.uint8),None,fx=.36,fy=.36,interpolation=cv2.INTER_AREA))
