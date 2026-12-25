"""Lay the two pages written by the rules on the real lines of f26v and f31r: every pen stroke, in order, in sheet pixels. Writes work/strokes.pkl"""
import json,pickle,numpy as np,cv2,sys
sys.path.insert(0,'/home/claude/film/engine'); import pen
O='/home/claude/film/work/'; T=json.load(open(O+'text.json')); fold=int(np.load(O+'fold.npy'))
# left end x, baseline there, slope, right end (scan pixels, read off the real word boxes)
LN={'f26v':[(585,561,-.042,2650),(564,638,-.030,2683),(588,728,-.037,2700),(630,795,-.031,2684),(642,878,-.034,2688),(628,955,-.036,2717),(614,1040,-.037,2634),(634,1120,-.045,2709),(567,1206,-.045,1544)],
'f31r':[(321,512,.045,1557),(311,578,.028,1629),(306,628,.045,1597),(313,690,.045,1600),(318,784,.012,882),(315,845,.045,1714),(325,925,.032,1786),(327,980,.045,1628),(322,1072,.0,1038),(305,1137,-.002,1716),(308,1197,-.005,1733),(303,1254,-.008,1326),(307,1323,-.008,1234),(269,1384,-.030,1115),(288,1428,-.028,1075),(582,1493,-.02,963)]}
OFF={'f26v':(485,150,0),'f31r':(80,150,fold)}; XH={'f26v':29.,'f31r':25.}
rng=np.random.default_rng(31); W=[]
for pg in('f26v','f31r'):
    ox,oy,sx=OFF[pg]; u0=XH[pg]; log=iter(T['pages'][pg]['log']); notes=T['pages'][pg]['log']
    byline={}
    for x in notes: byline.setdefault(x['line'],[]).append(x)
    for li,(ln,(x0,y0,sl,x1)) in enumerate(zip(T['pages'][pg]['lines'],LN[pg])):
        ws=[pen.word(w,rng) for w in ln]; u=u0*(1+.03*rng.normal()); tot=sum(w for _,w in ws)*u; gaps=max(1,len(ln)-1); g=(x1-x0-tot)/gaps; g=np.clip(g,.62*u,2.1*u)
        if tot+g*gaps>(x1-x0)*1.03: u*=(x1-x0)/(tot+g*gaps); 
        x=x0; it=iter(byline[li]); 
        for w,(S,wd) in zip(ln,ws):
            info=[]; acc=''
            while acc!=w: e=next(it); info.append(e); acc+=e['w']
            P=[]; dy=2.2*rng.normal()
            for q in S: X=x+q[:,0]*u; Y=y0+sl*(X-x0)+dy-q[:,1]*u; P.append(np.c_[X-ox+sx,Y-oy].astype(np.float32))
            W.append(dict(page=pg,line=li,w=w,strokes=P,u=u,info=info,x0=x-ox+sx,x1=x+wd*u-ox+sx,y=y0+sl*(x-x0)-oy)); x+=wd*u+g*(1+.10*rng.normal())
pickle.dump(W,open(O+'strokes.pkl','wb')); print(len(W),'vords',sum(len(w['strokes']) for w in W),'strokes')
if __name__=='__main__':
    P=cv2.imread(O+'sheet_parch.png').astype(np.float32); ink=cv2.imread(O+'sheet_ink.png',0).astype(np.float32)/255; m=np.zeros(ink.shape,np.uint8)
    for w in W:
        for q in w['strokes']: pen.draw(m,q,.18*w['u'],38,.5)
    t=m/255.; cv2.imwrite(O+'sheet_text.png',m); col=np.array([.24,.33,.44],np.float32); I=P*(1-(np.maximum(ink*.9,0))[...,None]*(1-np.array([.30,.40,.52],np.float32)))*(1-(t*.94)[...,None]*(1-col)); I=np.clip(I,0,255).astype(np.uint8); cv2.imwrite(O+'sheet_written.png',I); cv2.imwrite('/tmp/s_w.jpg',cv2.resize(I,None,fx=.36,fy=.36,interpolation=cv2.INTER_AREA)); cv2.imwrite('/tmp/s_w1.jpg',I[260:1000,60:1400])
    paint=cv2.imread(O+'sheet_paint.png').astype(np.float32)/240; J=np.clip(P*paint*(1-(t*.94)[...,None]*(1-col)),0,255).astype(np.uint8); cv2.imwrite(O+'sheet_done.png',J)
