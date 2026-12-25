from core import *
import ctypes,math
VO=json.load(open(B+'audio/vo_words.json'))
# narration pieces: (raw start, raw end, film time)
CUTS=[(0.00,6.20),(6.70,15.80),(16.50,25.75),(26.25,40.45),(41.15,44.75),(45.35,59.30),(60.05,64.05),(64.65,71.15),(71.75,76.65),(77.25,81.05),(81.55,88.05),(88.60,99.30),(100.0,108.75)]
AT=[1.7,9.5,19.2,30.0,45.3,51.6,67.6,88.6,102.2,111.6,130.4,140.6,159.4]
S=dict(room=0.,others=9.0,over=18.7,book=29.4,table=44.9,dice=51.0,write=66.4,across=87.8,rules=101.8,desk=107.4,hand=112.6,paint=117.8,back=129.6,stats=139.9,end=158.6); TOTAL=171.0
ORDER=list(S); XF=.55
def say(word,k,occ=0):
    """film time at which a word of piece k is spoken"""
    a,b=CUTS[k]; q=[w for w in VO if a-.05<=w[1]<=b and w[0].lower().strip('.,:;?!')==word.lower()]; return q[occ][1]-a+AT[k]
def dur(n): i=ORDER.index(n); return (S[ORDER[i+1]] if i+1<len(ORDER) else TOTAL)-S[n]
CREAM=(244,238,226); GOLD=(255,214,140)
class Room:
    def __init__(s): s.c=Clip(SR+'v_room.mp4',0,.86,(0,0,1.0),(70,18,1.13))
    def at(s,t):
        f=s.c.at(t,9.6); k=pulse(t,1.0,8.6,.8); f=foot(f,900,k,.72); f=text(f,'An imagined workshop, about 1420',W/2,1020,46,'italic-400',op=k,anchor='ms'); return f*(1-.0)*ez(ramp(t,0,1.3))
class Others:
    def __init__(s): s.c=Clip(SR+'v_others.mp4',0,.80,(-60,10,1.03),(95,-20,1.16))
    def at(s,t):
        f=s.c.at(t,10.2); T=t+S['others']
        f=foot(f,900,ez(ramp(T,say('stars',1)-.4,say('stars',1)+.1)),.80)
        for w,x,y,k in (('Stars',620,1022,'stars'),('Baths',960,1022,'baths'),('Herbs',1300,1022,'herbs')): a=say(k,1); f=text(f,w,x,y,54,'italic-400',op=ez(ramp(T,a-.1,a+.35)),anchor='ms')
        return f
class Over:
    def __init__(s):
        s.im=cv2.imread(O+'u_over.png'); s.big=cv2.resize(cv2.imread(O+'f_over.png'),None,fx=1.75,fy=1.75,interpolation=cv2.INTER_CUBIC); g=cv2.GaussianBlur(s.big,(0,0),2.); s.big=cv2.addWeighted(s.big,1.4,g,-.4,0)
    def at(s,t):
        T=t+S['over']; k=1.75
        P=[(0,768,432,1.25),(say('book',2)-.2,560,175,2.15),(say('sheet',2)-.35,1255,385,2.05),(say('fresh',2)-.2,770,490,1.62),(29.9,770,500,1.5)]
        x,y,z=P[0][1:]
        for (t0,*a),(t1,*b) in zip(P,P[1:]):
            st=t1-S['over']; e=ez(ramp(t,st-.75 if t1<29 else st-3.2,st+.65 if t1<29 else st+.3)); x,y,z=lerp(x,b[0],e),lerp(y,b[1],e),lerp(z,b[2],e)
        x=np.clip(x,W/2/z,1536-W/2/z); y=np.clip(y,H/2/z,864-H/2/z); q=z/k; M=np.float32([[q,0,W/2-x*z],[0,q,H/2-y*z]]); f=cv2.warpAffine(s.big,M,(W,H),flags=cv2.INTER_AREA if q<1 else cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
        for a,b,s_ in ((say('book',2)-.1,say('sheet',2)-.45,'A book, in German'),(say('sheet',2)-.1,say('fresh',2)-.4,'A sheet of tables'),(say('fresh',2),29.5,'New parchment, the drawing already in')): op=pulse(T,a,b,.3); f=foot(f,900,op,.80); f=text(f,s_,W/2,1022,48,'italic-400',op=op,anchor='ms')
        return f
KEEP=[('heiz','hot'),('trucken','dry'),('grade','degree'),('gesoten','boil')]
class Book:
    def __init__(s):
        s.a=cv2.imread(O+'book.png'); s.b=cv2.imread(O+'book_blank.png'); pos=pickle.load(open(O+'book_pos.pkl','rb')); s.box=[next(p for p in pos if p[0]==w) for w,_ in KEEP]; h,w=s.a.shape[:2]; m=np.zeros((h,w),np.float32)
        for _,x,y,ww,hh,*_ in s.box: cv2.rectangle(m,(int(x-10),int(y-34)),(int(x+ww+8),int(y+hh+30)),1.,-1)
        s.m=cv2.GaussianBlur(m,(0,0),4)[...,None]; s.d=(s.b*.80+s.a*.20)*(1-s.m)+s.a*s.m; s.d=s.d.astype(np.uint8)
    def at(s,t):
        T=t+S['book']; e=ez(ramp(t,0,15.5)); M=cam(lerp(800,765,e),lerp(400,330,e),lerp(1.22,1.48,e),lerp(20,14,e),-1.2,1.,W/2,430)
        fd=ez(ramp(T,say('keeps',3)-.1,say('matter',3)+.3)); f=cv2.warpPerspective(s.a,M,(W,H),flags=cv2.INTER_LINEAR).astype(np.float32)
        if fd>0: f+=(cv2.warpPerspective(s.d,M,(W,H),flags=cv2.INTER_LINEAR).astype(np.float32)-f)*fd
        for (w,x,y,ww,hh,*_),(g,en) in zip(s.box,KEEP): a=say({'hot':'Hot','dry':'dry','degree':'degree','boil':'boil'}[en],3,1); f=glow(f,M,x,y-20,ww,hh+34,ez(ramp(T,a-.1,a+.3)),pad=8)
        f*=light((120-t*7,60),.10); f=dof(f,400,4.); k=pulse(T,30.9,say('keeps',3)+.0,.4); f=foot(f,835,ez(ramp(T,30.5,31.1)),.93)
        f=text(f,'Wild marjoram is hot and dry in the third degree.',W/2,962,48,'italic-400',op=k,anchor='ms'); f=text(f,'Boiled with wine and drunk, it is good.',W/2,1026,48,'italic-400',op=k,anchor='ms')
        x=W/2-600
        for i,(g,en) in enumerate(KEEP): a=say(en,3,1); op=ez(ramp(T,a-.1,a+.3)); f=text(f,g,x+i*400,968,58,'normal-500',op=op,anchor='ms'); f=text(f,en,x+i*400,1028,46,'italic-400',GOLD,op=op,anchor='ms')
        if t<.0: pass
        return text(f,'Breslau medicine book, about 1300',W/2,92,34,'italic-400',col=(86,62,44),shadow=False,op=pulse(t,.6,7.4,.5)*.95,anchor='ms')
ROWS=[('heisz','hot','edaiin'),('trocken','dry','ee'),('grad','degree','od'),('sieden','boil','eos')]
class Table:
    def __init__(s): s.a=cv2.imread(O+'table.png'); s.pos,s.F=pickle.load(open(O+'table_pos.pkl','rb'))
    def base(s,t,cx,cy,z,tilt=15,roll=1.,sy=H/2): M=cam(cx,cy,z,tilt,roll,1.,W/2,sy); return cv2.warpPerspective(s.a,M,(W,H),flags=cv2.INTER_AREA,borderValue=(38,56,78)).astype(np.float32),M
    def at(s,t):
        e=ez(ramp(t,0,7)); f,M=s.base(t,1040,lerp(900,925,e),lerp(.745,.775,e),14,1.,432); T=t+S['table']
        for i,(w,en,end) in enumerate(ROWS): x,y,ww,hh,ex,ew,by=s.pos[w]; a=45.7+i*.95; f=glow(f,M,x,y,ww,hh,ez(ramp(T,a,a+.35)),pad=6)
        f*=light((-60,20-t*6),.10); f=dof(f,440,3.); f=foot(f,850,1.,.94)
        for i,(w,en,end) in enumerate(ROWS): a=45.7+i*.95; op=ez(ramp(T,a,a+.35)); X=210+i*425; f=text(f,en,X,1012,50,'italic-400',GOLD,op=op); f=glyphs(f,end,X+width(en,50,'italic-400')+36,1012,34,op=op)
        return f
class Dice:
    """light die 5, dark die 1: the next word from his book. Then 4 and 6: the front, off the fronts table."""
    def __init__(s):
        s.oak=cv2.imread(SR+'oak.png'); s.oak=cv2.resize(s.oak,(int(W*1.25),int(H*1.25)),interpolation=cv2.INTER_CUBIC); s.lib=ctypes.CDLL('/home/claude/film/engine/libdie.so'); s.tab=Table(); s.cache={}
        s.t1=say('first',5)-S['dice']-.15; s.t2=say('second',5)-S['dice']-.55; s.land=.95
        s.up={1:np.eye(3),6:np.diag([1.,-1,-1]),2:np.float64([[0,0,-1],[0,1,0],[1,0,0]]),5:np.float64([[0,0,1],[0,1,0],[-1,0,0]]),3:np.float64([[1,0,0],[0,0,-1],[0,1,0]]),4:np.float64([[1,0,0],[0,0,1],[0,-1,0]])}
        s.end={1:(((-.95,.05),5,.35),((.75,-.35),1,-.5)),2:(((-.80,-.25),4,-.30),((.95,.15),6,.42))}
    def rot(s,ax,a): ax=np.array(ax,float); ax/=np.linalg.norm(ax); K=np.array([[0,-ax[2],ax[1]],[ax[2],0,-ax[0]],[-ax[1],ax[0],0]]); return np.eye(3)+np.sin(a)*K+(1-np.cos(a))*K@K
    def state(s,n,u):
        """dice n (1st or 2nd throw), u = 0..1 of the roll"""
        P=[];R=[]
        for j,((x,y),face,yaw) in enumerate(s.end[n]):
            q=1-(1-u)**2.2; x0,y0=(5.2+j*.8,-2.6-j*.7) if n==1 else (5.6-j*.5,-1.2-j*1.3); hop=abs(math.sin(math.pi*min(1,(u*1.04))**.72*3.0))*(1-u)**1.25*2.3; X,Y=lerp(x0,x,q),lerp(y0,y,q); A=(1-u)**1.9*(9.5+j*2.1); ax=(y0-y+.4*j,-(x0-x),.55); Rf=s.rot((0,0,1),yaw)@s.up[face]; r=s.rot(ax,-A)@Rf; ext=.5*np.abs(r[2]).sum(); P+=[X,Y,max(ext*.98 if u<1 else .5,.5)+hop]; R+=list(r.flatten())
        return P,R
    def draw(s,f,n,u,cx,cy,sz):
        w,h=1500,940; key=(n,round(u,4))
        if u>=1 and key in s.cache: rgba,sh=s.cache[key]
        else:
            P,R=s.state(n,u); fl=ctypes.POINTER(ctypes.c_float); p=np.float32(P); r=np.float32(R); col=np.float32([.66,.80,.90,.13,.20,.33]); cam_=np.float32([0,-6.4,8.2,0,0,.15]); rgba=np.zeros((h,w,4),np.float32); sh=np.zeros((h,w),np.float32); s.lib.render(w,h,p.ctypes.data_as(fl),r.ctypes.data_as(fl),col.ctypes.data_as(fl),cam_.ctypes.data_as(fl),ctypes.c_float(.60),rgba.ctypes.data_as(fl),sh.ctypes.data_as(fl))
            sh=cv2.GaussianBlur(sh,(0,0),2.2)
            if u>=1: s.cache[key]=(rgba,sh)
        x0,y0=int(cx-w/2),int(cy-h/2); X0,Y0,X1,Y1=max(0,x0),max(0,y0),min(W,x0+w),min(H,y0+h)
        if X1<=X0 or Y1<=Y0: return f   # rolled out of sight
        a=rgba[Y0-y0:Y1-y0,X0-x0:X1-x0]; b=sh[Y0-y0:Y1-y0,X0-x0:X1-x0,None]; r=f[Y0:Y1,X0:X1]; r*=1-.80*b; r*=1-a[...,3:]; r+=np.clip(a[...,:3],0,1.1)*255; return f
    def table(s,k,t):
        """the fronts part of the table sheet, the cell lit"""
        x,y,ww,hh,fr=s.tab.F[('other','e',11)]; e=ez(k); f,M=s.tab.base(t,lerp(1080,x+30,e*.75),lerp(2150,y+20,e*.9),lerp(.92,1.40,e),14,.8,400); return f,M,(x,y,ww,hh,fr)
    def at(s,t):
        T=t+S['dice']; zz=1+.035*ramp(t,0,15); M=np.float32([[zz/1.0,0,W/2-1200*zz],[0,zz,H/2-675*zz]]); f=cv2.warpAffine(s.oak,M,(W,H),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT).astype(np.float32); f=cv2.GaussianBlur(f,(0,0),1.2)
        n=1 if t<s.t2-.05 else 2; u=ramp(t,(s.t1 if n==1 else s.t2)-.55,(s.t1 if n==1 else s.t2)+.85)
        out=ez(ramp(t,s.t2-.45,s.t2-.1)) if n==1 else 0
        if u>0 and out<1: f=s.draw(f,n,u,W/2+out*1900,H/2-70+out*300,1)
        f*=light((30,100),.15)*1.12; a=say('word',5)-.4; b=s.t2-.40; f=foot(f,850,ez(ramp(T,a-.4,a)),.90)
        k=pulse(T,a,S['dice']+b,.3); f=text(f,'5 or 6: the next word from his book',W/2,962,50,'normal-400',op=k,anchor='ms')
        wx=W/2-250; f=text(f,'heiz',wx,1036,52,'normal-500',op=k); f=text(f,'hot',wx+120,1036,46,'italic-400',GOLD,op=k); f=glyphs(f,'edaiin',wx+265,1036,34,op=k)
        g0=say('front',5)+.35; k2=pulse(T,S['dice']+s.t2+.55,g0+.3,.25); f=text(f,'4, then 6: that square of the fronts table',W/2,1010,50,'normal-400',op=k2,anchor='ms')
        c=ez(ramp(T,g0,g0+.5))
        if c>0:
            g,M2,(x,y,ww,hh,fr)=s.table(ramp(T,g0,say('ending',5)+.9),t); g=glow(g,M2,x+4,y+8,ww-10,hh-14,ez(ramp(T,g0+.35,g0+.7)),pad=2,k=.5); g*=light((30,40),.10); g=dof(g,430,3.2); g=foot(g,800,1.,.94); f+=(g-f)*c
            o1=ez(ramp(T,say('front',5,1)-.05,say('front',5,1)+.3)); j=ez(ramp(T,say('one',5)-.25,say('one',5)+.35)); o2=ez(ramp(T,say('ending',5)-.15,say('ending',5)+.25)); u_=lerp(46,56,j); w1=gwidth('k',u_); wd=gwidth('kedaiin',u_); X1=lerp(W/2-330,W/2-wd/2,j); X2=lerp(W/2+110,W/2-wd/2+w1-6,j)
            f=glyphs(f,'k',X1,985,u_,op=o1*(1-j)); f=glyphs(f,'edaiin',X2,985,u_,op=o2*(1-j)); f=glyphs(f,'kedaiin',W/2-wd/2,985,u_,op=j); f=text(f,'front',W/2-300,1046,36,'italic-400',GOLD,op=o1*(1-j),anchor='ms'); f=text(f,'ending: hot',W/2+240,1046,36,'italic-400',GOLD,op=o2*(1-j),anchor='ms'); f=text(f,'one Voynich word',W/2,1056,36,'italic-400',GOLD,op=j,anchor='ms')
        return f
class Pen:
    """every stroke with its time. seconds from t0; speed in small-letter heights a second"""
    def __init__(s,words,t0,speed=17.,up=.055,gap=.20,dips=(),dipt=1.7):
        s.ev=[]; t=t0; rng=np.random.default_rng(12); ink=1.; last=None
        for i,w in enumerate(words):
            if i in dips: s.ev.append(('dip',t,t+dipt,last)); t+=dipt; ink=1.
            for j,q in enumerate(w['strokes']):
                L=np.r_[0,np.cumsum(np.hypot(*np.diff(q,axis=0).T))]/w['u']; d=L[-1]/speed+.045; d*=1+.10*rng.normal(); 
                if last is not None: g=(gap if j==0 else up)+np.hypot(*(q[0]-last))/w['u']/60.; s.ev.append(('up',t,t+g,last,q[0])); t+=g
                s.ev.append(('ink',t,t+d,q,L/L[-1],w,ink)); t+=d; last=q[-1]; ink=max(.62,ink-.0052)
        s.end=t
    def tip(s,t):
        """pen point on the sheet, height"""
        for e in s.ev:
            if t<=e[2]:
                u=ramp(t,e[1],e[2])
                if e[0]=='ink': v=.65*u+.35*ez(u); q=e[3]; return np.array([np.interp(v,e[4],q[:,0]),np.interp(v,e[4],q[:,1])]),0.
                if e[0]=='up': return e[3]+(e[4]-e[3])*ez(u),math.sin(math.pi*u)*min(1,(e[2]-e[1])*2.6)
                a=ez(min(1,u*2.6))-ez(max(0,(u-.62)/.38)); return e[3]+np.array([900.,-420.])*a,a
        e=s.ev[-1]; return e[3][-1],min(1,(t-e[2])*2)
class Write:
    """close up: the first line and into the second, at the speed of a practised hand"""
    SC=1.7; X0,Y0,X1,Y1=0,0,2860,1130
    def __init__(s,t0=1.0):
        q=pickle.load(open(O+'strokes.pkl','rb')); s.w=q; x0,y0,x1,y1=s.X0,s.Y0,s.X1,s.Y1; sc=s.SC; P=cv2.imread(O+'sheet_parch.png')[y0:y1,x0:x1]; s.base=cv2.resize(P,None,fx=sc,fy=sc,interpolation=cv2.INTER_CUBIC); h,w=s.base.shape[:2]; import sheet
        fine=sheet.nz(h,w,2.2,91)*1.6+sheet.nz(h,w,4.5,92)*1.4; g=cv2.Sobel(fine,cv2.CV_32F,1,1,ksize=3); s.base=np.clip(s.base+(g*.9)[...,None],0,255).astype(np.uint8); s.m=np.zeros((h,w),np.uint8); s.wet=np.zeros((h,w),np.uint8); rng=np.random.default_rng(7); s.tex=np.clip(.90+.07*sheet.nz(h,w,9,93)+.05*sheet.nz(h,w,3,94),.62,1.).astype(np.float32)
        for v in q[:4]:
            for a in v['strokes']: s.ink(s.m,a,v,.80,None)
        s.p=Pen(q[4:40],t0,dips=(5,)); s.done=0; s.last=-1; s.h=Cut(SR+'hand4k_c.png',.50,21); s.wt=None; s.t=None; s.ang=0
    def ink(s,m,q,w,val,upto): 
        z=np.zeros_like(m) if False else m; P=(q-[s.X0,s.Y0])*s.SC; P=P if upto is None else P[:upto]; pen.draw(z,P,.165*w['u']*s.SC,38,.55)
    def step(s,t):
        s.wet=cv2.multiply(s.wet,.985)
        while s.done<len(s.p.ev):
            e=s.p.ev[s.done]
            if e[0]!='ink':
                if t<e[2]: break
                s.done+=1; continue
            if t<e[1]: break
            u=ramp(t,e[1],e[2]); v=.65*u+.35*ez(u); n=int(np.searchsorted(e[4],v))+1; s.ink(s.m,e[3],e[5],1,max(2,n)); s.ink(s.wet,e[3][max(0,n-14):],e[5],1,min(14,n))
            if t>=e[2]: s.ink(s.m,e[3],e[5],1,None); s.done+=1
            else: break
    def at(s,t):
        t0=s.t if s.t is not None else -1.
        for x in np.arange(t0+1/60,t+1e-6,1/60): s.step(x)
        s.t=t; tip,l=s.p.tip(t); w=s.p.tip(max(0,t-.18))[0]*.5+s.p.tip(max(0,t-.45))[0]*.5
        def path(u):   # where the camera looks: eased along the writing, two lines
            return np.mean([s.p.tip(max(0.,u+d))[0] for d in np.linspace(-1.3,1.5,15)],0)
        c=path(t); z=lerp(1.26,1.42,ez(ramp(t,0,14))); C=(np.clip(c[0]+250,790,2060),np.clip(c[1]+75,482,720)); M=cam(C[0]-s.X0,C[1]-s.Y0,z,17,-.6,s.SC); f=cv2.warpPerspective(s.base,M,(W,H),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
        a=cv2.warpPerspective(s.m,M,(W,H),flags=cv2.INTER_LINEAR).astype(np.float32)/255; tx=cv2.warpPerspective(s.tex,M,(W,H),flags=cv2.INTER_LINEAR); q=cv2.warpPerspective(s.wet,M,(W,H),flags=cv2.INTER_LINEAR).astype(np.float32)[...,None]/255
        col=np.array([.21,.29,.39],np.float32)*(1-q*.55); f*=1-(a*tx)[...,None]*(1-col); f*=light((160-t*9,40),.11); mv=lambda p:np.array(proj(M,(p[0]-s.X0)*s.SC,(p[1]-s.Y0)*s.SC)); sp=mv(tip); sw=mv(w); d=sp-sw; ang=np.clip(math.radians(-d[1]*.045+d[0]*.010),-.07,.07); s.ang+=(ang-s.ang)*.35
        f=s.h.on(f,(sp[0]+l*10,sp[1]-l*16),s.ang,l); return dof(f,520,3.4)
class Sheet:
    def __init__(s):
        s.P=cv2.imread(O+'sheet_parch.png'); s.al=cv2.imread(O+'sheet_alpha.png',0); s.ink=cv2.imread(O+'sheet_ink.png',0); s.paint=cv2.imread(O+'sheet_paint.png'); s.q=pickle.load(open(O+'strokes.pkl','rb')); s.oak=cv2.resize(cv2.imread(SR+'oak.png'),(3072,1728),interpolation=cv2.INTER_CUBIC)
    def desk(s,M,z):
        A=M@np.array([[2.35,0,-1260],[0,2.35,-290],[0,0,1.]]); f=cv2.warpPerspective(s.oak,A,(W,H),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT).astype(np.float32)*.92; a=cv2.warpPerspective(s.al,M,(W,H),flags=cv2.INTER_AREA).astype(np.float32)/255; sh=cv2.GaussianBlur(cv2.warpAffine(a,np.float32([[1,0,15*z/.4],[0,1,20*z/.4]]),(W,H)),(0,0),15*z/.4); f*=(1-.60*sh)[...,None]; return f,a[...,None]
class Across(Sheet):
    """the rest of both leaves, fast"""
    def __init__(s,first=14):
        super().__init__(); s.h=Cut(SR+'hand_long2.png',.38,21); ic=np.array([.30,.40,.52],np.float32); s.base=np.clip(s.P*(1-(s.ink.astype(np.float32)/255*.9)[...,None]*(1-ic)),0,255).astype(np.uint8); s.m=np.zeros(s.ink.shape,np.uint8); s.n=0; s.first=first; s.N=len(s.q); s.t=-1
        L={}
        for i,w in enumerate(s.q): L.setdefault((w['page'],w['line']),[]).append(i)
        ln=list(L.values()); s.tm=np.zeros(s.N); T0,T1=.5,11.9; seg=np.array([sum(len(s.q[i]['w']) for i in l if i>=first)+3. for l in ln]); seg[2:]*=1; e=np.r_[0,np.cumsum(seg)]/seg.sum(); s.lt=T0+(T1-T0)*e; s.ln=ln
        for l,a,b in zip(ln,s.lt,s.lt[1:]):
            for k,i in enumerate(l): s.tm[i]=a+(b-a)*(.06+.86*(k+1)/len(l)) if i>=first else -9
    def tip(s,t):
        k=int(np.clip(np.searchsorted(s.lt,t)-1,0,len(s.ln)-1)); a,b=s.lt[k],s.lt[k+1]; u=ramp(t,a,b); l=s.ln[k]; A,B_=s.q[l[0]],s.q[l[-1]]; v=ramp(u,.06,.92); x=lerp(A['x0'],B_['x1'],v); y=lerp(A['y'],B_['y'],v)
        if u<.06 and k: P=s.q[s.ln[k-1][-1]]; x,y=lerp(P['x1'],x,ez(.5+u/.12)),lerp(P['y'],y,ez(.5+u/.12))
        if u>.92 and k<len(s.ln)-1: N=s.q[s.ln[k+1][0]]; x,y=lerp(x,N['x0'],ez((u-.92)/.16)),lerp(y,N['y'],ez((u-.92)/.16))
        return np.array([x,y-12+9*math.sin(t*46)])
    def at(s,t):
        while s.n<s.N and s.tm[s.n]<=t:
            w=s.q[s.n]
            for p in w['strokes']: pen.draw(s.m,p,.18*w['u'],38,.5)
            s.n+=1
        e=ez(ramp(t,0,6.5)); g=ez(ramp(t,5.0,12.5)); cx=lerp(lerp(1250,1650,e),2345,g); cy=lerp(lerp(720,980,e),1735,g); z=lerp(lerp(.94,.60,e),.292,g); M=cam(cx,cy,z,lerp(17,13,g),lerp(-.6,-1.1,e)); f,a=s.desk(M,z); p=cv2.warpPerspective(s.base,M,(W,H),flags=cv2.INTER_AREA).astype(np.float32); m=cv2.warpPerspective(s.m,M,(W,H),flags=cv2.INTER_AREA).astype(np.float32)[...,None]/255; p*=1-m*.95*(1-np.array([.21,.29,.39],np.float32)); f=f*(1-a)+p*a
        f*=light((620-t*92,30+t*22),.20); out=ez(ramp(t,12.0,13.0)); K=15; acc=np.zeros((H//2,W//2,4),np.float32); a0=None
        for i in range(K):
            q=np.array(proj(M,*s.tip(t+(i-(K-1)/2)*.0021)))+[out*900,out*500]; A=s.h.mat(q,.03*math.sin(t*9)); A2=A.copy()*.5; acc+=cv2.warpAffine(s.h.im,A2,(W//2,H//2),flags=cv2.INTER_AREA).astype(np.float32)/K
            if i==K//2: a2=np.radians(5.5); S_=s.h.mat((q[0]+12,q[1]+17),.03*math.sin(t*9)+a2).copy(); S_[:,:2]*=4*.985; S_[:,2]=np.array([q[0]+12,q[1]+17])-S_[:,:2]@(s.h.o/4); f*=(1-.44*cv2.warpAffine(s.h.sh,S_,(W,H),flags=cv2.INTER_LINEAR).astype(np.float32)/255)[...,None]
        L_=cv2.resize(acc,(W,H),interpolation=cv2.INTER_CUBIC); L_=np.clip(L_,0,255); f*=1-L_[...,3:]/255; f+=L_[...,:3]*LH
        return dof(f,500,2.6)
class Rules:
    def __init__(s): s.c=Clip(SR+'v_room.mp4',1.2,.9,(-430,-40,1.75),(-250,-60,1.62))
    def at(s,t): f=s.c.at(t,6.); k=pulse(t,.5,5.4,.4); f=foot(f,900,k,.80); return text(f,'Same rules, other tables',W/2,1022,48,'italic-400',op=k,anchor='ms')
class Desk:
    def __init__(s):
        s.c=Clip(SR+'v_desk3.mp4',.2,.9,(0,0,1.0),(40,-10,1.10)); m=np.zeros((H,W),np.uint8); cv2.fillPoly(m,[np.int32([(0,0),(945,0),(940,300),(880,364),(812,436),(762,476),(702,512),(630,562),(598,606),(596,735),(W,735),(W,H),(0,H)])],255); m=cv2.GaussianBlur(m,(0,0),9); a=m.astype(np.float32)[...,None]/255
        f0=s.c.fr[0].astype(np.float32); s.c.fr=[np.clip(f0*a+x*(1-a),0,255).astype(np.uint8) for x in s.c.fr[:150]]   # the bench and its things stay still
    def at(s,t): return s.c.at(t,6.)
class HandOver:
    def __init__(s): s.c=Clip(SR+'v_hand.mp4',0.,.74,(0,0,1.0),(-20,20,1.08))
    def at(s,t): return s.c.at(t,6.)
class Paint(Sheet):
    """the colour goes on: a brush among the leaves, then the whole sheet"""
    def __init__(s):
        super().__init__(); s.h=Cut(SR+'brush.png',1.02,20); ic=np.array([.21,.29,.39],np.float32); m=cv2.imread(O+'sheet_text.png',0).astype(np.float32)[...,None]/255; P=s.P.astype(np.float32)*(1-m*.94*(1-ic)); s.A=np.clip(P*(1-(s.ink.astype(np.float32)/255*.9)[...,None]*(1-np.array([.30,.40,.52],np.float32))),0,255).astype(np.uint8); pr=s.paint.astype(np.float32)/240; s.Bp=np.clip(P*np.minimum(pr,1-(s.ink.astype(np.float32)/255*.55)[...,None]*(1-np.array([.30,.40,.52],np.float32))),0,255).astype(np.uint8)
        import sheet; h,w=s.ink.shape; sat=(pr.max(2)-pr.min(2)>.13).astype(np.uint8); sat=cv2.morphologyEx(sat,cv2.MORPH_CLOSE,np.ones((15,15),np.uint8)); n,lab,st,cen=cv2.connectedComponentsWithStats(cv2.resize(sat,(w//4,h//4),interpolation=cv2.INTER_NEAREST)); yy,xx=np.mgrid[0:h//4,0:w//4]; T=np.full((h//4,w//4),6.6,np.float32); T+=2.2*np.clip((xx*4/w)*.55+(1-yy*4/h)*.45,0,1)+.25*sheet.nz(h//4,w//4,30,71)
        # the close part: the leaves right of the stem on f26v, in the order a brush would take them
        s.path=[(0.35,(1395,1760)),(1.2,(1500,1700)),(1.9,(1610,1640)),(2.7,(1760,1580)),(3.5,(1900,1540)),(4.2,(2030,1560)),(4.9,(2130,1700)),(5.6,(2080,1870)),(6.3,(1900,1950))]
        ts=np.array([a for a,_ in s.path]); xs=np.array([p for _,p in s.path],float); D=np.full(T.shape,1e9,np.float32); 
        for u in np.arange(ts[0],ts[-1],.05): x=np.interp(u,ts,xs[:,0]); y=np.interp(u,ts,xs[:,1]); d=np.hypot(xx*4-x,yy*4-y); hit=(d<118)&(D>1e8); D[hit]=u+d[hit]/118*.28
        near=D<1e8; s.T=np.where(near,D+.10*sheet.nz(h//4,w//4,7,72)+.12*sheet.nz(h//4,w//4,18,73),T).astype(np.float32); s.T=cv2.resize(cv2.GaussianBlur(s.T,(0,0),1.),(w,h),interpolation=cv2.INTER_LINEAR); s.ts,s.xs=ts,xs
    def at(s,t):
        g=ez(ramp(t,5.6,8.8)); cx=lerp(lerp(1640,1880,ez(ramp(t,0,6))),2345,g); cy=lerp(lerp(1700,1660,ez(ramp(t,0,6))),1735,g); z=lerp(lerp(1.02,.96,ez(ramp(t,0,6))),.290+.010*ramp(t,8.5,12),g); M=cam(cx,cy,z,lerp(18,12,g),lerp(1.2,-.6,g)); f,a=s.desk(M,z); fl=cv2.INTER_AREA if z<.8 else cv2.INTER_LINEAR; A=cv2.warpPerspective(s.A,M,(W,H),flags=fl).astype(np.float32); Bp=cv2.warpPerspective(s.Bp,M,(W,H),flags=fl).astype(np.float32); T=cv2.warpPerspective(s.T,M,(W,H),flags=cv2.INTER_LINEAR)
        k=np.clip((t-T)/.22,0,1)[...,None]; wet=np.clip(1-(t-T)/1.6,0,1)[...,None]*k; df=np.clip(np.abs(Bp-A).max(2,keepdims=True)/40.,0,1); p=A+(Bp-A)*k; p*=1-.20*wet*df; f=f*(1-a)+p*a; f*=light((420-t*18,120),.14)
        o=1-ez(ramp(t,6.2,6.9))
        if o>0:
            u=min(t,s.ts[-1]); x=np.interp(u,s.ts,s.xs[:,0])+26*math.sin(t*8.3); y=np.interp(u,s.ts,s.xs[:,1])+34*math.sin(t*6.1+.8); q=proj(M,x,y); f=s.h.on(f,(q[0]+(1-o)*900,q[1]+(1-o)*600),.05*math.sin(t*6.1),.05+.9*(1-o))
        return dof(f,520,2.8)
class Back(Sheet):
    """read back: the endings on the first line give his notes again"""
    def __init__(s):
        super().__init__(); ic=np.array([.21,.29,.39],np.float32); y0,y1=0,1500; s.y0=y0; sc=1.5; s.sc=sc; import sheet; P=cv2.resize(cv2.imread(O+'sheet_done.png')[y0:y1,:2500],None,fx=sc,fy=sc,interpolation=cv2.INTER_CUBIC); g=cv2.GaussianBlur(P,(0,0),2.2); s.im=cv2.addWeighted(P,1.5,g,-.5,0); s.N=[]
        for w in s.q[:9]:
            for e in w['info']:
                if e['note']: 
                    n=len(pen.TOK.findall(e['front'])); k0=sum(len(pen.G[t][0]) for t in pen.TOK.findall(e['front'])) if e['front'] else 0; pts=np.vstack(w['strokes'][k0:]); s.N.append((e['word'],e['raw'],pts.min(0),pts.max(0),w))
        s.en={'heiszen':'called','heisz':'hot','trocken':'dry','grad':'degree','sieden':'boiled'}; s.fill=[(np.vstack(w['strokes']).min(0),np.vstack(w['strokes']).max(0)) for w in s.q[:9] if not any(e['note'] for e in w['info'])]
    def at(s,t):
        T=t+S['back']; e=ez(ramp(t,0,10)); M=cam(lerp(1120,1160,e),lerp(590,535,e)-s.y0,lerp(.90,.98,e),13,2.2,s.sc,W/2,500); f=cv2.warpPerspective(s.im,M,(W,H),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).astype(np.float32); u=s.sc
        dk=ez(ramp(T,say('skip',10)-.1,say('skip',10)+.6))
        if dk>0:
            m=np.zeros((H,W),np.uint8)
            for *_,a,b,w in s.N: q=np.float32([proj(M,X*u,(Y-s.y0)*u) for X,Y in((a[0]-9,a[1]-14),(b[0]+9,a[1]-14),(b[0]+9,b[1]+12),(a[0]-9,b[1]+12))]); cv2.fillConvexPoly(m,np.int32(q),255)
            f*=1-(1-cv2.GaussianBlur(m,(0,0),9).astype(np.float32)[...,None]/255)*.42*dk
        t0=say('look',10)
        for i,(w,raw,a,b,_) in enumerate(s.N): f=glow(f,M,a[0]*u,(a[1]-s.y0)*u,(b[0]-a[0])*u,(b[1]-a[1])*u,ez(ramp(T,t0+i*.18,t0+i*.18+.3)),pad=12,k=.40)
        f*=light((60,60),.09); f=dof(f,400,2.8); t1=say('notes',10)-.1; f=foot(f,835,ez(ramp(T,t1-.6,t1-.1)),.93)
        for i,(w,raw,a,b,_) in enumerate(s.N):
            X,Y=proj(M,(a[0]+b[0])/2*u,(a[1]-s.y0)*u); op=ez(ramp(T,t1+i*.36,t1+i*.36+.35)); x=W/2+(i-2)*310; f=text(f,raw,x,966,56,'normal-500',op=op,anchor='ms'); f=text(f,s.en[w],x,1028,46,'italic-400',GOLD,op=op,anchor='ms')
        return f
STAT=[('Guessing the next letter','entropy, in bits','3.11','2.12','2.08',1),('Common words and rare words','slope of the Zipf curve','1.08','1.04','0.96',1),('Words repeated from the line above','near repeats','11.9%','7.1%','7.2%',1),('Long words near long words','autocorrelation of word length','\u22120.08','0.15','0.08',0),('Each line behaves as a unit','LAAFU, in bits','0.00','0.15','0.08',0)]
class Stats:
    def __init__(s):
        import sheet; s.P=np.clip(sheet.parchment(1300,2200,seed=140,base=(186,208,222)),0,255).astype(np.uint8); D=(52,40,30); s.D=D; s.R=(150,48,36)
    def at(s,t):
        T=t+S['stats']; e=ramp(t,0,19); z=1.0+.03*e; f=cv2.warpAffine(s.P,np.float32([[z,0,W/2-1100*z],[0,z,H/2-650*z]]),(W,H),flags=cv2.INTER_LINEAR).astype(np.float32); f*=light((200-t*6,60),.10); D=s.D; k=dict(col=D,shadow=False)
        f=text(f,'How close does it get?',190,170,66,'normal-500',op=ez(ramp(t,.4,1.)),**k); X=(1040,1300,1560); h=ez(ramp(t,1.2,1.9))
        for x,a,b in zip(X,('Plain German','The manuscript','By these rules'),('about 1300 to 1487','Beinecke MS 408','our writing')): f=text(f,a,x,258,36,'normal-600' if x==X[2] else 'normal-500',op=h,anchor='ms',**k); f=text(f,b,x,296,27,'italic-400',op=h*.8,anchor='ms',**k)
        a3=say('three',11); a2=say('two',11)
        for i,(n,sub,g,m,o,ok) in enumerate(STAT):
            y=392+i*112; op=ez(ramp(t,2.0+i*.42,2.6+i*.42)); L=ramp(t,1.9+i*.42,2.9+i*.42)
            if L>0: r=f[y-72:y-70,190:int(190+1580*ez(L))]; r*=.55
            f=text(f,n,190,y,42,'normal-500',op=op,**k); f=text(f,sub,190,y+34,27,'italic-400',op=op*.8,**k)
            for x,v,w_ in zip(X,(g,m,o),('normal-400','normal-500','normal-600')): f=text(f,v,x,y+12,46,w_,op=op*(.72 if x==X[0] else 1),anchor='ms',**k)
            q=ez(ramp(T,(a3 if ok else a2)+(i if ok else i-3)*.28,(a3 if ok else a2)+(i if ok else i-3)*.28+.4)); f=text(f,'close' if ok else 'part way',1745,y+11,38,'italic-500',col=(40,92,58) if ok else s.R,op=q,anchor='ms',shadow=False)
        f=text(f,'The rules were tuned on the manuscript itself, so this shows a fit. It is no proof.',190,985,32,'italic-400',op=ez(ramp(T,say('halfway',11)+.3,say('halfway',11)+1.)),**k); return f
class End(Sheet):
    def __init__(s): super().__init__(); s.im=cv2.imread(O+'sheet_done.png')
    def at(s,t):
        e=ez(ramp(t,0,12)); z=lerp(.40,.294,e); M=cam(lerp(1900,2345,e),lerp(1450,1735,e),z,lerp(17,12,e),lerp(1.4,-.4,e)); f,a=s.desk(M,z); p=cv2.warpPerspective(s.im,M,(W,H),flags=cv2.INTER_AREA).astype(np.float32); f=f*(1-a)+p*a; f*=light((60+t*20,60),.17); f=dof(f,520,2.4); T=t+S['end']
        k=ez(ramp(t,8.7,9.6)); f*=1-.80*k; f=text(f,'We don\u2019t know that it was done like this.',W/2,350,64,'normal-500',op=k,anchor='ms'); f=text(f,'It could have been.',W/2,440,64,'italic-400',GOLD,op=ez(ramp(t,9.3,10.)),anchor='ms')
        for i,l in enumerate(('The words on the page were written by the rules. They are not the original text.','Plants: Beinecke MS 408, ff. 26v and 31r, Yale University Library. German: Breslau medicine book, about 1300.','Workshop and people: computer-made pictures. Music: Resonet in laudibus, Moosburg, 1360.')): f=text(f,l,W/2,640+i*52,32,'normal-400',op=ez(ramp(t,9.8,10.6))*.92,anchor='ms')
        return f*(1-ez(ramp(t,11.6,12.4)))
SOFT={'room','others','over','rules','desk','hand'}
CL=dict(room=Room,others=Others,over=Over,book=Book,table=Table,dice=Dice,write=Write,across=Across,rules=Rules,desk=Desk,hand=HandOver,paint=Paint,back=Back,stats=Stats,end=End)
def frame(n,o,t,j,nxt=None,o2=None):
    f=grade(o.at(t),j,soft=n in SOFT); d=dur(n)
    if o2 is not None and t>d-XF: k=ez((t-(d-XF))/XF); f=f+(grade(o2.at(t-d),j,soft=nxt in SOFT)-f)*k
    return f
if __name__=='__main__':
    import subprocess,time
    n=sys.argv[1]; o=CL[n](); i=ORDER.index(n)
    if '--at' in sys.argv:
        for x in sorted(float(v) for v in sys.argv[sys.argv.index('--at')+1].split(',')): cv2.imwrite(B+f'work/still_{n}_{x:05.2f}.jpg',grade(o.at(x),int(x*30),soft=n in SOFT).astype(np.uint8),[1,92])
        sys.exit()
    nx=ORDER[i+1] if i+1<len(ORDER) else None; o2=None; N0=int(round(S[n]*FPS)); N1=int(round((S[nx] if nx else TOTAL)*FPS)); tmp=B+f'shots/{n}_tmp.mp4'; p=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s',f'{W}x{H}','-r',str(FPS),'-i','-','-c:v','libx264','-crf','17','-preset','fast','-pix_fmt','yuv420p','-color_primaries','bt709','-color_trc','bt709','-colorspace','bt709','-vf','scale=out_color_matrix=bt709','-video_track_timescale','15360',tmp],stdin=subprocess.PIPE); t0=time.time()
    for j in range(N0,N1):
        t=j/FPS-S[n]
        if nx and o2 is None and t>dur(n)-XF-.05: o2=CL[nx]()
        p.stdin.write(frame(n,o,t,j,nx,o2).astype(np.uint8).tobytes())
    p.stdin.close(); r=p.wait(); assert r==0; import os; os.rename(tmp,B+f'shots/{n}.mp4'); print(n,N1-N0,'frames',round(time.time()-t0),'s',flush=True)
