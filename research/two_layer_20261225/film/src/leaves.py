"""His German book (Breslau medicine book, about 1300: the entry he works from) and his table sheet (real herbal B table), written with the pen engine. work/book.png, work/table.png + positions."""
import json,pickle,cv2,numpy as np,sys
sys.path.insert(0,'/home/claude/film/engine'); import pen,goth,sheet
O='/home/claude/film/work/'; T=json.load(open('/home/claude/fresh_20261223/work/t116_print_herbalB.json')); TX=json.load(open(O+'text.json'))
OLD=dict(x.split('=') for x in 'arznei=ercenie|auge=ouge|bauch=buch|baum=boum|benehmen=benemen|beschreiben=schriben|blatt=blat|blume=blume|böse=bose|bringen=bringen|buch=buoch|capitel=capitel|essen=ezzen|essich=ezzich|frau=vrouwe|frucht=vrucht|gehen=gen|geschwür=swer|grad=grat|grosz=groz|gut=gut|heilen=heilen|heisz=heiz|heiszen=heizen|helfen=helfen|hitze=hitze|honig=honic|kalt=kalt|kommen=komen|kraut=crut|lassen=lazen|legen=legen|leib=lip|machen=machen|magen=mage|meister=meister|mensch=mensche|mischen=mischen|natur=nature|nehmen=nemen|nennen=nennen|nutzen=nutzen|öl=ole|pflaster=plaster|saft=saf|same=same|sieden=sieden|sprechen=sprechen|stoszen=stozen|thun=tun|trinken=trinken|trocken=trucken|tugend=tugent|vermengen=mengen|wachsen=wahsen|wasser=wazzer|weh=we|wein=win|weisz=wiz|wurzel=wurz'.split('|'))
def ink(P,m,col=(.21,.29,.39),k=.94): return P*(1-(m/255.*k)[...,None]*(1-np.array(col,np.float32)))
def put(m,E,w,x,y,u,rng,nib=.2,ang=40,rnd=.3):
    S,W=E.word(w,rng)
    for q in S: pen.draw(m,np.c_[x+q[:,0]*u,y-q[:,1]*u],nib*u,ang,rnd)
    return W*u
def book():
    H,W=2000,2900; P=sheet.parchment(H,W,seed=60,base=(176,201,217)); rng=np.random.default_rng(8); m=np.zeros((H,W),np.uint8); red=np.zeros((H,W),np.uint8); pos=[]
    words=[w.lower() for w in TX['source']]; words=[''.join(c for c in w if c in goth.L) for w in words]; words=[w for w in words if w]; words=words[1:]; words[0]='riganum'
    x=np.arange(W)-W/2; P-=(np.exp(-(x/60.)**2)*62+np.exp(-(x/260.)**2)*20)[None,:,None]
    for pg,(x0,x1) in enumerate(((190,1330),(1590,2720))):
        for k in range(17):
            y=250+k*96; cv2.line(red,(x0-20,y+4),(x1+20,y+4),34,1); 
        cv2.line(red,(x0-20,120),(x0-20,1880),34,1); cv2.line(red,(x1+20,120),(x1+20,1880),34,1)
    it=iter(words); fin=False; k0=0
    for pg,(x0,x1) in enumerate(((190,1330),(1590,2720))):
        for k in range(17):
            y=250+k*96; X=x0; u=43.
            if pg==0 and k<2: X=x0+172
            row=[]; tot=0
            while True:
                try: w=next(it) if not row or row[-1] is not None else None
                except StopIteration: break
                wd=goth.word(w,np.random.default_rng(1))[1]*u
                if X+tot+wd>x1+30: held=w; break
                row.append(w); tot+=wd+.46*u; held=None
            gap=(x1-X-(tot-.46*u*len(row)))/max(1,len(row)-1); gap=min(gap,.95*u)
            for w in row: wd=put(m,goth,w,X,y,u,rng,.21,40,.25); pos.append((w,X,y-1.0*u,wd,1.0*u,pg,k)); X+=wd+gap
            if held: it=iter([held]+list(it))
    # the red O that opens the entry
    for q,w_ in (([(92,22),(34,58),(10,112),(40,166),(92,186),(146,160),(166,104),(140,48),(92,22)],22),([(98,40),(70,104),(98,170)],7),([(112,44),(126,104),(110,168)],7)):
        a=pen.smooth([(x0_+p_[0],172+p_[1]-6) for p_ in q for x0_ in (178,)]); pen.draw(red,a.astype(np.float32),w_,40,.35)
    r0=np.where(red>60,red,0); cv2.imwrite(O+'book_blank.png',np.clip(ink(ink(P,r0.astype(np.uint8),(.22,.24,.72),.9),np.where(red<=60,red,0).astype(np.uint8),(.45,.5,.55),1.),0,255).astype(np.uint8))
    P=ink(P,m); r=np.where(red>60,red,0); P=ink(P,r.astype(np.uint8),(.22,.24,.72),.9); P=ink(P,np.where(red<=60,red,0).astype(np.uint8),(.45,.5,.55),1.)
    cv2.imwrite(O+'book.png',np.clip(P,0,255).astype(np.uint8)); pickle.dump(pos,open(O+'book_pos.pkl','wb')); return pos
def table():
    W,H=2100,2880; P=sheet.parchment(H,W,seed=70,base=(188,210,224)); rng=np.random.default_rng(9); m=np.zeros((H,W),np.uint8); r=np.zeros((H,W),np.uint8); pos={}; F={}
    ws=sorted(zip(T['words']['0'],T['strip']),key=lambda x:OLD[x[0]])
    X=[110,760,1410]; u=31.; dy=69
    for c in range(3):
        for k in range(20):
            w,e=ws[c*20+k]; y=170+k*dy; put(m,goth,OLD[w],X[c],y,u,rng,.21,40,.25); wd=put(m,pen,e,X[c]+345,y,u,rng,.18,38,.5); pos[w]=(X[c]-10,y-1.25*u,345+wd+20,1.9*u,X[c]+345,wd,y)
        cv2.line(r,(X[c]+318,95),(X[c]+318,170+19*dy+30),120,2,cv2.LINE_AA)
        if c: cv2.line(r,(X[c]-46,80),(X[c]-46,170+19*dy+34),150,3,cv2.LINE_AA)
    y0=170+19*dy+88; cv2.line(r,(70,y0-46),(W-70,y0-46),150,3,cv2.LINE_AA)
    # the fronts: rows 'line', 'y', 'other' x kinds a e o y; 18 columns
    ks=[('line','a'),('line','e'),('line','o'),('line','y'),('y','a'),('y','e'),('y','o'),('y','y'),('other','a'),('other','e'),('other','o'),('other','y')]; cw=102; x0=196; rh=97; u2=20.5
    for d in range(18): # the faces, as dots, along the top: light die 1-2 3-4 5-6, dark 1..6
        g=d//6; k=d%6+1; cx=x0+d*cw+cw/2-6
        for a,b in {1:[(0,0)],2:[(-1,-1),(1,1)],3:[(-1,-1),(0,0),(1,1)],4:[(-1,-1),(1,-1),(-1,1),(1,1)],5:[(-1,-1),(1,-1),(0,0),(-1,1),(1,1)],6:[(-1,-1),(-1,0),(-1,1),(1,-1),(1,0),(1,1)]}[k]: cv2.circle(m,(int(cx+a*9),int(y0-8+b*9)),4,235,-1,cv2.LINE_AA)
    for i,(rw,k) in enumerate(ks):
        y=y0+78+i*rh; put(m,pen,{'a':'a','e':'e','o':'o','y':'y'}[k],110,y,27,rng,.18,38,.5)
        for d in range(18):
            f=T['fronts'][f'{rw}|{k}'][d]; cx=x0+d*cw
            if f: S,w_=pen.word(f,np.random.default_rng(1)); uu=min(u2,(cw-16)/w_); wd=put(m,pen,f,cx+4,y,uu,rng,.19,38,.5)
            else: cv2.line(m,(int(cx+20),int(y-8)),(int(cx+48),int(y-9)),190,3,cv2.LINE_AA); wd=30
            F[(rw,k,d)]=(cx-4,y-2.7*u2,cw,3.6*u2,f)
        cv2.line(r,(80,int(y+34)),(W-70,int(y+34)),70 if (i+1)%4 else 150,2 if (i+1)%4 else 3,cv2.LINE_AA)
    for d in range(19): cv2.line(r,(x0+d*cw-10,y0-36),(x0+d*cw-10,int(y0+78+11*rh+34)),60 if d%6 else 150,2 if d%6 else 3,cv2.LINE_AA)
    P=ink(P,m); P=ink(P,r,(.33,.36,.62),.75); cv2.imwrite(O+'table.png',np.clip(P,0,255).astype(np.uint8)); pickle.dump((pos,F),open(O+'table_pos.pkl','wb')); print('fronts end y',y0+78+11*rh+34,'of',H)
if __name__=='__main__':
    p=book(); table(); print([w for w,*_ in p[:30]]); a=cv2.imread(O+'book.png'); b=cv2.imread(O+'table.png'); cv2.imwrite('/tmp/bk.jpg',cv2.resize(a,None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA)); cv2.imwrite('/tmp/tb.jpg',cv2.resize(b,None,fx=.6,fy=.6,interpolation=cv2.INTER_AREA))
