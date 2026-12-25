"""Shared tools of the film: perspective camera over a flat sheet, window light, hand and brush cut-outs with shadow, captions, grade."""
import cv2,numpy as np,pickle,json,sys
from PIL import Image,ImageDraw,ImageFont
sys.path.insert(0,'/home/claude/film/engine'); import pen,goth
B='/home/claude/film/'; O=B+'work/'; SR=B+'src/'; W,H,FPS=1920,1080,30
cv2.setNumThreads(1)
ez=lambda x:(lambda y:y*y*(3-2*y))(min(1.,max(0.,x)))
lerp=lambda a,b,t:a+(b-a)*t
def ramp(t,a,b): return min(1.,max(0.,(t-a)/(b-a))) if b>a else float(t>=a)
def pulse(t,a,b,f=.35): return ez(ramp(t,a,a+f))*(1-ez(ramp(t,b-f,b)))
def cam(cx,cy,z,tilt=16.,roll=0.,sc=1.,sx=W/2,sy=H/2):
    """3x3 matrix from texture pixels to screen. (cx,cy) texture point (in base units) at (sx,sy); z screen px per base unit; sc texture px per base unit"""
    th=np.radians(tilt); r=np.radians(roll); f=2600.; c,s=np.cos(r),np.sin(r)
    pts=np.float32([[-600,-400],[600,-400],[600,400],[-600,400]]); out=[]
    for x,y in pts: X,Y=x*z,y*z; X,Y=X*c-Y*s,X*s+Y*c; d=f/(f-Y*np.sin(th)); out.append([sx+X*d,sy+Y*np.cos(th)*d])
    return cv2.getPerspectiveTransform(np.float32([[(cx+x)*sc,(cy+y)*sc] for x,y in pts]),np.float32(out))
def proj(M,x,y): v=M@np.array([x,y,1.]); return v[0]/v[2],v[1]/v[2]
_yy,_xx=np.mgrid[0:H,0:W].astype(np.float32)
VIG=(1-.30*np.clip((((_xx-W*.47)/(W*.64))**2+((_yy-H*.46)/(H*.72))**2),0,1.6)**1.5)[...,None].astype(np.float32)
FALL=(1.10-.20*(_xx/W)-.11*(_yy/H))[...,None].astype(np.float32)
def _glass():
    """light through round panes, thrown aslant"""
    n=700; g=np.zeros((n*2,n*3),np.float32)
    for j in range(-1,22):
        for i in range(-1,32): cv2.circle(g,(int(i*70+(j%2)*35),int(j*62)),29,1.,-1,cv2.LINE_AA)
    for k in range(0,n*3,280): g[:,k:k+16]=0
    M=np.float32([[1.7,.62,-300],[-.34,1.35,300]]); g=cv2.warpAffine(g,M,(W*2,H*2),flags=cv2.INTER_LINEAR); return cv2.GaussianBlur(g,(0,0),30)
GLASS=_glass()
def light(shift=(0,0),k=.10):
    x,y=int(np.clip(W*.35+shift[0],0,W-1)),int(np.clip(H*.35+shift[1],0,H-1)); g=GLASS[y:y+H,x:x+W]; m=np.clip(1.25-(_xx/W)*.9-(_yy/H)*.5,0,1); return FALL*(1-.35*k)+(g*m)[...,None]*k*1.9
GR=[np.random.default_rng(i).normal(0,1,(H,W,1)).astype(np.float32) for i in range(6)]
def grade(f,n,warm=1.,grain=1.7,soft=False):
    if soft: f=f*(1-(1-VIG)*.42)*1.04; f=f/255.; f=np.clip(f,0,1.2); f=f/(1+np.clip(f-.86,0,1)*.9); return np.clip(f*255+GR[n%6]*grain*.8,0,255)
    f=f*VIG*.955; f=f/255.; f=np.clip(f,0,1.3); f=f*(1+.10*f)/(1+.10*f*f*1.0+.0); f=np.clip(f,0,1); f=f*f*(3-2*f)*.22+f*.78; f*=np.array([1.0,1.0,1.0],np.float32) if warm else 1.; return np.clip(f*255+GR[n%6]*grain,0,255)
class Cut:
    """a cut-out on magenta: tip in source pixels, scaled to k, turned by a about the tip"""
    def __init__(s,f,k,turn=0.,wrist=(.72,.72)):
        a=cv2.imread(f); h,w=a.shape[:2]; fa=a.astype(np.float32); d=np.minimum(fa[...,0],fa[...,2])-fa[...,1]; al=1-np.clip((d-26)/150,0,1); al=np.clip((al-.12)/.80,0,1); al=cv2.erode(al,np.ones((3,3),np.uint8)) if w>2000 else al
        lim=fa[...,1]+22; spill=np.clip((.5*(fa[...,0]+fa[...,2])-lim),0,None)*(cv2.GaussianBlur(al,(0,0),w/340.)<.985); fa[...,0]-=spill; fa[...,2]-=spill; cl=fa[...,0]>fa[...,2]-4; fa[...,2]=np.where(cl,np.minimum(fa[...,2],fa[...,1]+3),fa[...,2]); fa=np.clip(fa,0,255)
        ys,xs=np.where(al>.5); i=np.argmin(xs); tip=np.array([xs[i]+w*.0012,np.median(ys[xs<xs[i]+w*.002])]); s.src=tip
        th=np.radians(turn); D=int(max(w,h)*k*1.5); s.o=np.array([D*.16,D*.40]); M=np.float32([[k*np.cos(th),-k*np.sin(th),0],[k*np.sin(th),k*np.cos(th),0]]); M[:,2]=s.o-M[:,:2]@tip
        p=np.dstack([fa*al[...,None],al*255]).astype(np.uint8)
        if k<.6: q=cv2.resize(p,None,fx=max(k,.12),fy=max(k,.12),interpolation=cv2.INTER_AREA); M[:,:2]/=max(k,.12); 
        else: q=p
        s.im=cv2.warpAffine(q,M,(D,D),flags=cv2.INTER_LINEAR); s.wr=s.o+(np.float32([[k*np.cos(th),-k*np.sin(th)],[k*np.sin(th),k*np.cos(th)]])@(np.array([w,h])*np.array(wrist)-tip)); s.D=D
        g=cv2.resize(s.im[...,3],None,fx=.25,fy=.25,interpolation=cv2.INTER_AREA); s.sh=cv2.GaussianBlur(g,(0,0),max(1.,9*k*1.6))
    def mat(s,tip,ang): c,n=np.cos(ang),np.sin(ang); R=np.float32([[c,-n],[n,c]]); return np.c_[R,np.array(tip)-R@s.o].astype(np.float32)
    def on(s,f,tip,ang=0.,lift=0.,op=1.,dark=.46):
        """lay shadow, then hand, onto float frame f"""
        A=s.mat(tip,ang); a2=ang+np.radians(5.5); S=s.mat((tip[0]+4+lift*26,tip[1]+7+lift*34),a2).copy(); S[:,:2]*=4*.985; S[:,2]=np.array([tip[0]+4+lift*26,tip[1]+7+lift*34])-S[:,:2]@(s.o/4)
        sh=cv2.warpAffine(s.sh,S,(W,H),flags=cv2.INTER_LINEAR).astype(np.float32)/255; f*=(1-dark*op*sh)[...,None]
        p=cv2.warpAffine(s.im,A,(W,H),flags=cv2.INTER_LINEAR).astype(np.float32); al=p[...,3:]/255*op; f*=1-al; f+=p[...,:3]*op*LH; return f
LH=(1.04-.16*(_xx/W)-.08*(_yy/H))[...,None].astype(np.float32)
_F={}
def font(n,s):
    if (n,s) not in _F: _F[n,s]=ImageFont.truetype(B+f'fonts/G-{n}.ttf',s)
    return _F[n,s]
_T={}
def text(f,s,x,y,size=44,face='normal-400',col=(244,238,226),op=1.,anchor='ls',shadow=True,track=0):
    if op<=.003: return f
    key=(s,size,face,track)
    if key not in _T:
        ft=font(face,size); w=int(sum(ft.getlength(c)+track for c in s) if track else ft.getlength(s))+40; h=int(size*1.9); im=Image.new('L',(w,h),0); d=ImageDraw.Draw(im)
        if track:
            X=20
            for c in s: d.text((X,int(size*1.25)),c,font=ft,fill=255,anchor='ls'); X+=ft.getlength(c)+track
        else: d.text((20,int(size*1.25)),s,font=ft,fill=255,anchor='ls')
        a=np.array(im); _T[key]=(a,cv2.GaussianBlur(a,(0,0),size*.16),w-40)
    a,b,w=_T[key]; X=int(round(x-20-(w if anchor[0]=='r' else w/2 if anchor[0]=='m' else 0))); Y=int(round(y-size*1.25)); h,ww=a.shape; x0,y0,x1,y1=max(0,X),max(0,Y),min(W,X+ww),min(H,Y+h)
    if x1<=x0 or y1<=y0: return f
    r=f[y0:y1,x0:x1]; A=a[y0-Y:y1-Y,x0-X:x1-X,None].astype(np.float32)/255*op
    if shadow: S=np.clip(b[y0-Y:y1-Y,x0-X:x1-X,None].astype(np.float32)/255*1.5,0,1)*op*.72; r*=1-S
    r*=1-A; r+=A*np.array(col[::-1],np.float32); return f
def foot(f,y0,op=1.,k=.90,soft=95):
    """a dark band at the foot for captions"""
    if op<=.003: return f
    g=np.clip((_yy-y0)/soft,0,1); g=(g*g*(3-2*g))[...,None]; f*=1-g*k*op; return f
def width(s,size,face='normal-400'): return font(face,size).getlength(s)
def scrim(f,y0,k,op=1.):
    """darken the foot of the picture so that captions read"""
    g=np.clip((_yy-y0)/(H-y0),0,1)[...,None]; f*=1-g*k*op; return f
_G={}
def glyphs(f,w,x,y,u,col=(244,238,226),op=1.,seed=2,nibw=.17,shadow=True):
    """a vord in the script, as caption"""
    if op<=.003: return f
    key=(w,round(u,1),seed,nibw)
    if key not in _G:
        S,wd=pen.word(w,np.random.default_rng(seed),.5); ww,hh=int((wd+2.2)*u),int(5.4*u); m=np.zeros((hh*2,ww*2),np.uint8)
        for q in S: pen.draw(m,np.c_[(q[:,0]+1.)*u*2,(3.4-q[:,1])*u*2],nibw*u*2,38,.5)
        a=cv2.resize(m,(ww,hh),interpolation=cv2.INTER_AREA); _G[key]=(a,cv2.GaussianBlur(a,(0,0),u*.22),wd*u)
    a,b,wd=_G[key]; X,Y=int(round(x-u)),int(round(y-3.4*u)); h,ww=a.shape; x0,y0,x1,y1=max(0,X),max(0,Y),min(W,X+ww),min(H,Y+h)
    if x1<=x0 or y1<=y0: return f
    r=f[y0:y1,x0:x1]; A=a[y0-Y:y1-Y,x0-X:x1-X,None].astype(np.float32)/255*op
    if shadow: r*=1-np.clip(b[y0-Y:y1-Y,x0-X:x1-X,None].astype(np.float32)/255*1.5,0,1)*op*.7
    r*=1-A; r+=A*np.array(col[::-1],np.float32); return f
def gwidth(w,u,seed=2): return pen.word(w,np.random.default_rng(seed),.5)[1]*u
def glow(f,M,x,y,w,h,op,col=(255,214,140),pad=10,k=.34):
    """a soft warm light laid on a rectangle of the page"""
    if op<=.003: return f
    q=np.float32([proj(M,*p) for p in((x-pad,y-pad),(x+w+pad,y-pad),(x+w+pad,y+h+pad),(x-pad,y+h+pad))]); x0,y0=np.floor(q.min(0)-40).astype(int); x1,y1=np.ceil(q.max(0)+40).astype(int); x0,y0,x1,y1=max(0,x0),max(0,y0),min(W,x1),min(H,y1)
    if x1<=x0 or y1<=y0: return f
    m=np.zeros((y1-y0,x1-x0),np.uint8); cv2.fillConvexPoly(m,np.int32((q-[x0,y0])*16),255,cv2.LINE_AA,4); m=cv2.GaussianBlur(m,(0,0),13).astype(np.float32)[...,None]/255*op
    r=f[y0:y1,x0:x1]; r*=1+m*(np.array(col[::-1],np.float32)/255*1.55-1)*k*1.4; return f
def dof(f,y_focus,s=3.2,span=.62):
    b=cv2.GaussianBlur(cv2.resize(f,None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA),(0,0),s*.8); b=cv2.resize(b,(W,H),interpolation=cv2.INTER_LINEAR); m=np.clip((np.abs(_yy-y_focus)/H-span*.42)/span,0,1)[...,None]; return f+(b-f)*m*m*(3-2*m)
class Clip:
    """a filmed clip, slowed by blending, with a slow push and the still laid over what must not move"""
    def __init__(s,f,t0=0.,rate=1.,a=(0,0,1.),b=(0,0,1.)):
        c=cv2.VideoCapture(f); s.fr=[]; 
        while True:
            ok,x=c.read()
            if not ok: break
            s.fr.append(x)
        s.t0,s.rate,s.a,s.b=t0,rate,a,b
    def at(s,t,T):
        u=max(0.,(s.t0+t*s.rate)*24); i=int(min(u,len(s.fr)-1)); j=min(i+1,len(s.fr)-1); k=min(1.,u-i) if i<len(s.fr)-1 else 0.; f=s.fr[i].astype(np.float32) if k<.02 else cv2.addWeighted(s.fr[i],1-k,s.fr[j],k,0,dtype=cv2.CV_32F)
        e=ez(.04+.92*ramp(t,0,T)); cx,cy,z=[lerp(p,q,e) for p,q in zip(s.a,s.b)]; M=np.float32([[z,0,W/2-(W/2+cx)*z],[0,z,H/2-(H/2+cy)*z]]); return cv2.warpAffine(f,M,(W,H),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
