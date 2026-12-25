"""T142: stain maps and likeness. -> work/maps_top.npz, work/maps_bot.npz"""
import cv2,json,sys,re,numpy as np
B='/home/claude/stains/'; P=json.load(open(B+'work/pages.json')); GW,GH=150,48; SHARE=.20
def plain(l): return re.fullmatch(r'\d+[rv]',l) is not None
def smap(p,bottom=False):
    a=cv2.imread(B+f"ext_yale/img/{p['i']:03d}.jpg"); h=int(a.shape[0]*SHARE); s=a[-h:][::-1] if bottom else a[:h]
    c=cv2.morphologyEx(s,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(13,13))); c=cv2.GaussianBlur(c,(0,0),4); l=cv2.cvtColor(c,cv2.COLOR_BGR2LAB).astype(np.float32); L,A,Bb=l[...,0],l[...,1],l[...,2]
    par=(L>135); low=slice(int(h*.55),h); ref=par[low]; 
    # parchment colour, column by column drift taken off with a wide blur of the lower half
    m=lambda z:np.median(z[low][ref]); L0,A0,B0=m(L),m(A),m(Bb)
    d=(L0-L)+.6*(Bb-B0); paint=(L<L0-52)|(A<A0-9)|(A>A0+13)|(Bb<B0-9)          # strong green, red, blue or very dark: left out
    paint=cv2.dilate(paint.astype(np.uint8),np.ones((9,9)))>0
    ok=(~paint).astype(np.float32); D=cv2.resize(d*ok,(GW,GH),interpolation=cv2.INTER_AREA); K=cv2.resize(ok,(GW,GH),interpolation=cv2.INTER_AREA); D=np.where(K>.4,D/np.maximum(K,.01),0); K=(K>.4)
    if p['label'].endswith('v'): D,K=D[:,::-1],K[:,::-1]            # gutter left, outer edge right, as on a recto
    return D.astype(np.float32),K
if __name__=='__main__':
    for n,b in(('top',False),('bot',True)):
        q=[p for p in P if plain(p['label'])]; M=[smap(p,b) for p in q]; np.savez_compressed(B+f'work/maps_{n}.npz',D=np.array([m[0] for m in M]),K=np.array([m[1] for m in M]),lab=np.array([p['label'] for p in q])); print(n,len(q))
    z=np.load(B+'work/maps_top.npz'); T=[]
    for i,l in enumerate(z['lab']):
        t=np.where(z['K'][i],np.clip(z['D'][i]*5+60,0,255),0).astype(np.uint8); t=cv2.resize(t,(300,96)); cv2.putText(t,l,(4,16),0,.5,255,1); T.append(t)
    T+=[np.zeros_like(T[0])]*(-len(T)%6); cv2.imwrite('/tmp/maps.png',np.vstack([np.hstack(T[i:i+6]) for i in range(0,len(T),6)]))
