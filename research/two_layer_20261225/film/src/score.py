"""Score, sounds and mix for the film. Tune: Resonet in laudibus (Moosburg Gradual, 1360), arranged here for harp, flute, fiddles and small organ on VSCO-2 samples (CC0)."""
import numpy as np,soundfile as sf,pickle,re,sys,json
from scipy.signal import fftconvolve,butter,sosfilt,sosfiltfilt
sys.path.insert(0,'/home/claude/film/engine'); SR=48000; TOTAL=171.0; N=int(SR*TOTAL); rng=np.random.default_rng(1360)
BANK=pickle.load(open('samples.pkl','rb')); BANK['harp']=[(m,x) for m,x in BANK['harp'] if 33<m<90 and not(75.5<m<76 and len(x)<4*SR)]
def rms(x): return np.sqrt((x**2).mean())+1e-9
for k,L in BANK.items():
    for i,(m,x) in enumerate(L):
        g=1/np.abs(x[:SR]).max() if k=='harp' else .25/rms(x[int(.4*SR):int(3*SR)]); L[i]=(m,x*g)
def tone(inst,midi,dur,att=.02,rel=.25,det=0.):
    m,x=min(BANK[inst],key=lambda q:abs(q[0]-midi)); r=2**((midi+det-m)/12); n=int(min((dur+rel)*SR,(len(x)-2)/r)); p=np.arange(n)*r; i=p.astype(int); f=(p-i)[:,None].astype('float32'); y=x[i]*(1-f)+x[i+1]*f
    e=np.ones(n,'float32'); a=int(att*SR); 
    if a>1: e[:a]=np.sin(np.linspace(0,np.pi/2,min(a,n))[:a])[:n] if n>=a else 1
    b=min(n,int(rel*SR)); e[-b:]*=np.cos(np.linspace(0,np.pi/2,b))**1.5; return y*e[:,None]
def add(bus,y,t,g=1.,pan=0.):
    i=int(t*SR); 
    if i<0: y=y[-i:]; i=0
    n=min(len(y),len(bus)-i); 
    if n<=0: return
    a=(pan+1)*np.pi/4; bus[i:i+n]+=y[:n]*np.float32([np.cos(a)*1.414*g,np.sin(a)*1.414*g])
LY="c2 a4 f2 a4 c2 d4 c2. c2 a4 f2 a4 c2 d4 c2. bes2 bes4 bes2 c4 bes2 a4 g2 a4 c2 a4 f2 a4 g2 f4 g2 a4 f2 e4 f2. c'2. a2. c2. a2. f2 g4 a2 bes4 a2 g4 a2. f2 g4 a2 bes4 a2 g4 a2 a4 f2 e4 f2. c'2 c4 c2 c4 f2 e4 d2 c4 f2 e4 d2 c4 c2 b4 c2. f,2 g4 a2 bes4 c2 bes4 a2 g4 a2 g4 f2 e4 f1."
def tune():
    st='cdefgab'; semi=[0,2,4,5,7,9,11]; cur=7*5; out=[]; b=0.   # diatonic steps, c''=C5
    for w in LY.split():
        m=re.match(r"([a-g])(es)?([',]*)(\d)(\.?)$",w); s=st.index(m[1]); o=cur//7; c=min((7*q+s for q in (o-1,o,o+1)),key=lambda v:abs(v-cur)); c+=7*(m[3].count("'")-m[3].count(',')); cur=c; mid=12*(c//7+1)+semi[c%7]-(1 if m[2] else 0); d={'1':6. if m[5] else 4.,'2':3. if m[5] else 2.,'4':1.}[m[4]]; out.append((b,d,mid)); b+=d
    return out,b
T,BEATS=tune()
if __name__=='__main__' and '--tune' in sys.argv: print(BEATS,[(b,m) for b,d,m in T]); sys.exit()
music=np.zeros((N+SR*6,2),'float32')
BASS={5:41,9:41,0:41,10:46,2:46,7:36,4:36,11:43}
CAD={48:36,90:36,135:36,114:43,117:36}   # the closes: fourth to third over the note below, then home
def bassat(b):
    if int(round(b)) in CAD: return CAD[int(round(b))]
    n=[x for x in T if x[0]<=b+1e-6<x[0]+x[1]]; return BASS[n[0][2]%12] if n else 41
def verse(t0,q,b0,b1,plan,rit=None):
    """plan(beat) -> dict of gains: hm harp tune, ha harp chords, busy, fl flute, va viola fifths, vt viola tune an octave down, ce cello, org"""
    def tm(b):
        x=(b-b0)*q
        if rit and b>rit[0]: u=(b-rit[0]); x+=q*rit[1]*u*u/(2*(b1-rit[0]))*2
        return t0+x
    for b,d,m in T:
        if b<b0-1e-6 or b>=b1-1e-6: continue
        p=plan(b); t=tm(b)+rng.normal()*.007; L=tm(min(b+d,b1))-tm(b); acc=1.08 if b%3==0 else .90
        if p.get('hm'): add(music,tone('harp',m,L+.55,.001,.55),t,p['hm']*acc*(.9+.12*rng.random()),-.22)
        if p.get('fl'):
            ph=.90 if (b%12)>=9 else 1.; add(music,tone('flute' if p['fl']<.33 else 'flute3',m,L*.97,.05,.16),t+.004,1.9*p['fl']*ph,.18)
        if p.get('vt'): add(music,tone('viola',m-12,L*1.02,.10,.22),t,1.35*p['vt'],-.35)
    b=b0
    while b<b1-1e-6:
        p=plan(b); t=tm(b); r=bassat(b); r2=r+12 if r<43 else r; L=tm(min(b+3,b1))-t
        if p.get('ha'):
            g=p['ha']; H=[(0,r+12 if r<41 else r,1.),(2,r2+7,.62)]
            if p.get('busy'): H=[(0,r+12 if r<41 else r,1.),(1,r2+7,.6),(2,r2+12,.34)]
            for k,m,w in H:
                if b+k<b1: add(music,tone('harp',m,1.25,.001,.6),tm(b+k)+rng.normal()*.008,g*w*(.92+.12*rng.random()),-.12+.1*k)
        if p.get('ce'): add(music,tone('cello',r+12 if r<41 else r,L*1.08,.16,.35),t-.03,p['ce'],.30)
        if p.get('va'): add(music,tone('viola',r2+7,L*1.08,.18,.35),t-.03,p['va'],-.40); 
        b+=3
def drone(t0,t1,g,notes=(41,48),fade=2.5):
    """small organ holding F and C"""
    for k,m in enumerate(notes):
        t=t0
        while t<t1:
            L=min(9.,t1-t); y=tone('organ',m,L,1.4 if t==t0 else 1.0,1.2); add(music,y,t,g*(1. if k==0 else .7),(-.15,.2,0)[k%3])
            if t+L>=t1-.01: break
            t+=L-1.0
drone(.2,58.,.16); 
def v1(b):
    if b<24: return dict(hm=.50,ha=.24)
    if b<54: return dict(hm=.42,ha=.24,fl=.0 if b<42 else .0,ce=.10)
    if b<96: return dict(hm=.44,ha=.26,fl=.20,ce=.12)
    if b<120: return dict(hm=.42,ha=.24,vt=.12,ce=.10)
    return dict(hm=.36,ha=.16)
verse(1.4,.40,0,144,v1)
drone(58.5,66.4,.10)
for t,m,g in ((60.2,53,.22),(60.6,60,.18),(62.6,53,.18),(64.9,48,.20),(65.3,53,.20),(65.7,60,.22)): add(music,tone('harp',m,3,.001,.8),t,g,-.15)
drone(66.7,125.,.15)
def v2(b):
    if b<24: return dict(hm=.46,ha=.26)
    if b<54: return dict(fl=.38,ha=.34,hm=.18,busy=1,ce=.14)
    if b<96: return dict(fl=.42,hm=.34,ha=.36,busy=1,va=.12,ce=.18)
    if b<120: return dict(fl=.30,vt=.16,ha=.28,busy=1,ce=.16)
    return dict(fl=.36,vt=.18,ha=.30,hm=.26,ce=.18)
verse(66.9,.40,0,144,v2)
for i,(m,g) in enumerate(((41,.34),(48,.24),(53,.26),(60,.24),(57+12,.0),(60,.18),(53,.2),(48,.2),(41,.28),(48,.2),(53,.22),(60,.2))): 
    if g: add(music,tone('harp',m,3,.001,.8),125.2+i*.40,g,-.15)
drone(129.8,170.8,.15)
def v3(b):
    if b<78: return dict(hm=.44,ha=.24)
    if b<120: return dict(hm=.34,ha=.20,ce=.08)
    return dict(fl=.38,hm=.34,vt=.18,ha=.30,busy=1,ce=.20,va=.10)
verse(130.0,.449,54,144,v3,rit=(132,.5))
E2=T[-1]
# the room it is played in: a small panelled room, soft tail
L=int(1.9*SR); t=np.arange(L)/SR; ir=rng.normal(size=(L,2)).astype('float32')*np.exp(-t*6.9/1.75)[:,None]; ir=sosfilt(butter(2,[180,4800],'band',fs=SR,output='sos'),ir,axis=0); ir[:int(.018*SR)]=0; ir/=np.sqrt((ir**2).sum(0)).mean()
wet=np.stack([fftconvolve(music[:,c],ir[:,c])[:len(music)] for c in (0,1)],1); music=(music+.34*wet)[:N].astype('float32'); music=sosfilt(butter(2,60,'high',fs=SR,output='sos'),music,axis=0).astype('float32')
sf.write('music.wav',music/np.abs(music).max()*.8,SR,subtype='FLOAT'); print('music peak',np.abs(music).max(),'beats',BEATS)
