"""Sounds made to the picture (pen, dice, brush, parchment, room) and the mix with voice and music."""
import numpy as np,soundfile as sf,pickle,sys,math,subprocess,json
from scipy.signal import butter,sosfilt,sosfiltfilt,resample_poly
SR=48000; TOTAL=171.0; N=int(SR*TOTAL); rng=np.random.default_rng(8)
CUTS=[(0.00,6.20),(6.70,15.80),(16.50,25.75),(26.25,40.45),(41.15,44.75),(45.35,59.30),(60.05,64.05),(64.65,71.45),(71.75,76.65),(77.25,81.05),(81.55,88.05),(88.60,99.30),(100.0,108.75)]
AT=[1.7,9.5,19.2,30.0,45.3,51.6,67.6,88.6,102.2,111.6,130.4,140.6,159.4]
S=dict(room=0.,others=9.0,over=18.7,book=29.4,table=44.9,dice=51.0,write=66.4,across=87.8,rules=101.8,desk=107.4,hand=112.6,paint=117.8,back=129.6,stats=139.9,end=158.6)
W=json.load(open('vo_words2.json'))
def say(word,k,occ=0): a,b=CUTS[k]; q=[w for w in W if a-.05<=w[1]<=b and w[0].lower().strip('.,:;?!')==word.lower()]; return q[occ][1]-a+AT[k]
bp=lambda x,a,b,o=2: sosfilt(butter(o,[a,b],'band',fs=SR,output='sos'),x,axis=0)
def noise(n): return rng.normal(size=n).astype('float32')
fx=np.zeros((N,2),'float32')
def add(y,t,g,pan=0.):
    i=int(t*SR); y=y[max(0,-i):]; i=max(i,0); n=min(len(y),N-i); 
    if n>0: a=(pan+1)*np.pi/4; fx[i:i+n]+=y[:n,None]*np.float32([np.cos(a),np.sin(a)])*1.414*g
def scratch(speed,rough=1.):
    """quill on skin: band noise, louder and brighter with pen speed, catching on the grain. speed = array at SR, 0..1"""
    n=len(speed); a=bp(noise(n),900,3200); b=bp(noise(n),3000,8200); gr=sosfilt(butter(1,75,'low',fs=SR,output='sos'),noise(n)); gr/=gr.std(); gr=np.clip(1+.55*rough*gr,.05,3); s=sosfiltfilt(butter(1,38,'low',fs=SR,output='sos'),speed).clip(0); return ((.55*a+.85*b*s)*gr*s**.8).astype('float32')
def soft(y): r=np.sqrt((y[y!=0]**2).mean()); return np.tanh(y/(2.6*r))*2.6*r/ (r+1e-9)*.35
# 1. the close writing, stroke for stroke
sys.path.insert(0,'/home/claude/film/engine'); src=open('/home/claude/film/engine/film.py').read(); i=src.index('class Pen:'); j=src.index('class Write:'); ns={'np':np,'math':math}; exec("ramp=lambda t,a,b: min(1.,max(0.,(t-a)/(b-a)))\nez=lambda u:u*u*(3-2*u)\n"+src[i:j],ns)
q=pickle.load(open('/home/claude/film/work/strokes.pkl','rb')); P=ns['Pen'](q[4:40],1.0,dips=(5,)); D=S['across']-S['write']; n=int((D+.5)*SR); v=np.zeros(n,'float32'); down=[]; dips=[]
for e in P.ev:
    a,b=int(e[1]*SR),int(e[2]*SR)
    if a>=n: break
    if e[0]=='ink':
        u=np.linspace(0,1,max(2,b-a)); pts=e[3]; d=np.hypot(*np.diff(pts,axis=0).T)/e[5]['u']; turn=np.abs(np.interp(u,np.linspace(0,1,len(d)),d/d.max())); w=np.sin(np.pi*np.clip(u,.02,.98))**.45*(.55+.45*turn); m=min(b,n)-a; v[a:a+m]=w[:m]*.9; down.append(e[1])
    if e[0]=='dip': dips.append((e[1],e[2]))
v[int(D*SR):]*=np.linspace(1,0,n-int(D*SR)); add(soft(scratch(v)),S['write'],.165,-.12)
for t in down:
    if t<D and rng.random()<.6: k=int(.018*SR); add(bp(noise(k),700,2600)*np.exp(-np.arange(k)/SR*260),S['write']+t,.10,-.12)
def tap(f,dec,g,n=.12): t=np.arange(int(n*SR))/SR; return sum(a*np.sin(2*np.pi*x*t+p)*np.exp(-t/d) for x,d,a,p in zip(f,dec,g,(0,1,2,3,4,5,6,7))).astype('float32')
for a,b in dips:   # pen in the horn: two small dull knocks
    for u,g in ((.40,1.),(.52,.6)): add(tap((410,930,1720),(.018,.010,.006),(1,.6,.35)),S['write']+a+(b-a)*u,.05*g,.45)
# 2. the rest of the sheet, fast
n=int(11.6*SR); t=np.arange(n)/SR; sp=np.clip(np.abs(np.sin(np.pi*t*7.3+.6*np.sin(t*5.1)))**.6*(.75+.25*np.sin(t*3.3)),0,1).astype('float32'); gate=np.ones(n,'float32')
for x in np.arange(.4,11.4,.52): i=int((x+rng.normal()*.05)*SR); gate[max(0,i):i+int(.07*SR)]=.08
sp*=gate; sp[:int(.4*SR)]*=np.linspace(0,1,int(.4*SR)); sp[-int(.5*SR):]*=np.linspace(1,0,int(.5*SR)); add(soft(scratch(sp,.8)),S['across']+.35,.125,.0)
# 3. dice: bone and dark horn on oak
def hit(g,light): 
    t=np.arange(int(.16*SR))/SR; k=1.1 if light else .9; j=1+.05*rng.normal(); w=tap(np.array((168,315,520))*j,(.045,.030,.020),(1,.7,.45),.16)*.9; c=tap(np.array((2150,3720,5300,7600))*k*j,(.010,.007,.005,.004),(.9,.75,.6,.4),.16)*.55; z=noise(len(t))*np.exp(-t/.0016)*.6; return (w+c+z)*g
s1=say('first',5)-S['dice']-.15; s2=say('second',5)-S['dice']-.55
for st in (s1,s2):
    for d in (0,1):
        for k in (1,2,3):
            u=(k/3)**(1/.72)/1.04; T=st-.55+1.4*u+d*.034+rng.normal()*.006; add(hit((1-u)**.8+.10,d==0),S['dice']+T,.62,.35-.25*u)
        for u in np.sort(rng.uniform(.25,.93,6)): add(hit(.30*(1-u)+.05,d==0),S['dice']+st-.55+1.4*u+d*.02,.50,.2-.15*u)
# 4. handing over: parchment
def crackle(L,rate,env): 
    n=int(L*SR); y=np.zeros(n,'float32'); 
    for x in np.sort(rng.uniform(0,L,int(L*rate))):
        i=int(x*SR); k=int(rng.uniform(.002,.012)*SR); m=min(k,n-i); y[i:i+m]+=(noise(k)*np.exp(-np.arange(k)/k*4))[:m]*rng.lognormal(-.6,.7)
    y=bp(y,650,5200)+.25*bp(noise(n),300,1500); return y*env(np.linspace(0,1,n)).astype('float32')
add(crackle(2.6,120,lambda u:np.sin(np.pi*u)**1.2*(.5+.5*np.sin(u*17)**2)),S['hand']+.3,.22,-.1); add(crackle(1.8,140,lambda u:np.sin(np.pi*u)*(.4+.6*np.sin(u*13)**2)),S['hand']+3.0,.20,.2); add(crackle(.9,90,lambda u:np.sin(np.pi*u)),S['over']+.6,.05,.1)
# 5. brush
n=int(6.2*SR); t=np.arange(n)/SR; b=bp(noise(n),500,2300)*(np.abs(np.cos(t*8.3))**1.3*.8+.1)*np.clip(t/.3,0,1)*np.clip((6.2-t)/.6,0,1); add(b.astype('float32'),S['paint']+.35,.075,.05)
# 6. other pens in the room, and the room
def far(t0,t1,g,pan):
    n=int((t1-t0)*SR); t=np.arange(n)/SR; r=rng.uniform(4.5,6.5); s=np.abs(np.sin(np.pi*t*r+rng.uniform(0,6)+.8*np.sin(t*1.7)))**.7; on=(np.sin(t*rng.uniform(1.1,1.9)+rng.uniform(0,6))>-.45).astype('float32'); s=(s*on*np.minimum(1,np.minimum(t,(t1-t0)-t)/.8)).astype('float32'); y=soft(scratch(s)); add(sosfilt(butter(1,3800,'low',fs=SR,output='sos'),y),t0,g,pan)
for a,b in ((0.6,18.9),(101.9,112.8)):
    for g,p in ((.050,.35),(.032,-.55),(.024,-.1)): far(a,b,g,p)
far(18.7,30.,.016,-.5); far(112.8,118.2,.014,-.7)
air=np.stack([sosfilt(butter(2,[70,420],'band',fs=SR,output='sos'),noise(N)) for _ in (0,1)],1); lv=np.interp(np.arange(N)/SR,[0,1.5,28,31,66,68,87,101,103,128,131,158,160,169,171],[0,1,1,.5,.5,.6,.6,.6,1,1,.4,.4,.4,.3,0]); fx+=air*(lv*.010)[:,None].astype('float32')
# small room on the sounds
from scipy.signal import fftconvolve
L=int(.55*SR); ir=rng.normal(size=(L,2))*np.exp(-np.arange(L)/SR*6.9/.45)[:,None]; ir=sosfilt(butter(1,[250,5000],'band',fs=SR,output='sos'),ir,axis=0); ir/=np.sqrt((ir**2).sum(0)).mean(); fx=(fx+.22*np.stack([fftconvolve(fx[:,c],ir[:,c])[:N] for c in (0,1)],1)).astype('float32')
# voice
x,r=sf.read('vo2.wav',dtype='float32'); x=x if x.ndim==1 else x.mean(1); from math import gcd; g=gcd(SR,r); x=resample_poly(x,SR//g,r//g).astype('float32') if r!=SR else x; vo=np.zeros(N,'float32')
for (a,b),t in zip(CUTS,AT): y=x[int(a*SR):int(b*SR)].copy(); f=int(.012*SR); y[:f]*=np.linspace(0,1,f); y[-f*4:]*=np.linspace(1,0,f*4); i=int(t*SR); m=min(len(y),N-i); vo[i:i+m]+=y[:m]
vo=sosfilt(butter(2,75,'high',fs=SR,output='sos'),vo).astype('float32'); act=np.abs(vo)>10**(-42/20); vr=np.sqrt((vo[act]**2).mean()); vo*=10**(-19.5/20)/vr
env=np.sqrt(sosfiltfilt(butter(1,9,'low',fs=SR,output='sos'),vo**2).clip(1e-9)); over=np.clip(20*np.log10(env)+19.,0,None); vo*=(10**(-over*.5/20)).astype('float32'); vo*=10**(-19.5/20)/np.sqrt((vo[act]**2).mean())
# ducking: music down while he speaks, back up slowly
e=sosfiltfilt(butter(1,3.,'low',fs=SR,output='sos'),(np.abs(vo)>.004).astype('float32')).clip(0,1); hold=int(.35*SR); from scipy.ndimage import maximum_filter1d; k=100; ed=maximum_filter1d(e[::k],size=int(.9*SR/k)); ed=sosfiltfilt(butter(1,.9,'low',fs=SR/k,output='sos'),ed).clip(0,1); ed=np.interp(np.arange(N),np.arange(len(ed))*k,ed).astype('float32')
mu,_=sf.read('music.wav',dtype='float32'); ref=np.sqrt((mu[int(88*SR):int(124*SR)]**2).mean()); mu*=10**(-19./20)/ref; full=mu; mid=sosfiltfilt(butter(1,[700,3600],'band',fs=SR,output='sos'),mu,axis=0).astype('float32')
D_=float(sys.argv[1]) if len(sys.argv)>1 else 11.; du=10**(-D_*ed/20); mu=(mu-mid*(ed*.55)[:,None])*du[:,None]
dl=np.clip(np.arange(N)/SR,0,1.2)/1.2; end=np.clip((TOTAL-.05-np.arange(N)/SR)/2.2,0,1)**.8
fxd=fx*(1-.72*ed)[:,None]
out=(vo[:,None]*np.float32([1,1])+mu*end[:,None]+fxd*1.0*end[:,None]).astype('float32')*np.minimum(1,dl*4)[:,None].astype('float32')
def loud(x):
    r=subprocess.run(['ffmpeg','-hide_banner','-nostats','-f','f32le','-ar',str(SR),'-ac','2','-i','-','-af','ebur128=peak=true:framelog=quiet','-f','null','-'],input=x.astype('<f4').tobytes(),capture_output=True).stderr.decode(); import re; return float(re.findall(r'I:\s+(-?[\d.]+) LUFS',r)[-1]),float(re.findall(r'Peak:\s+(-?[\d.]+) dBFS',r)[-1]),float(re.findall(r'LRA:\s+(-?[\d.]+) LU',r)[-1])
def limit(x,c):
    up=resample_poly(x,4,1,axis=0); p=np.abs(up).max(1); p=p[:len(p)//4*4].reshape(-1,4).max(1); from scipy.ndimage import maximum_filter1d,uniform_filter1d; g=np.minimum(1,c/np.maximum(p,1e-9)); w=int(.004*SR); g=-maximum_filter1d(-g,2*w+1); g=uniform_filter1d(g,2*w+1); return x*g[:len(x),None].astype('float32'),20*np.log10(g.min())
g=10**((-15.-loud(out)[0])/20)
for _ in range(4): y,gr=limit(out*g,10**(-1.6/20)); l=loud(y); g*=10**((-15.-l[0])/20)
sf.write('master.wav',y,SR,subtype='PCM_24'); print('master LUFS %.1f, true peak %.1f dB, range %.1f, deepest limiting %.1f dB'%(*l,gr))
sf.write('mix_raw.wav',out,SR,subtype='FLOAT'); sf.write('stem_voice.wav',vo,SR,subtype='FLOAT'); sf.write('stem_music.wav',mu,SR,subtype='FLOAT'); sf.write('stem_fx.wav',fxd,SR,subtype='FLOAT')
# speech-band margin of the voice over everything else, line by line
sb=butter(2,[300,4000],'band',fs=SR,output='sos'); a=sosfilt(sb,vo); b=sosfilt(sb,(mu+fxd).mean(1)); M=[]
for (c,d),t in zip(CUTS,AT): i,j=int(t*SR),int((t+d-c)*SR); on=np.abs(vo[i:j])>.004; M.append(20*np.log10(np.sqrt((a[i:j][on]**2).mean())/np.sqrt((b[i:j]**2).mean())))
print('voice over bed, dB, line by line:',np.round(M,1)); 
for n,w in (('write 75-87',(75,87)),('across',(95,101)),('dice throw 1',(S['dice']+s1-.3,S['dice']+s1+.9)),('dice throw 2',(S['dice']+s2-.3,S['dice']+s2+.9)),('hand',(113,117)),('end',(160,170))):
    i,j=[int(z*SR) for z in w]; print(n,'music %.1f  sounds %.1f dB rms, sounds peak %.2f'%(20*np.log10(np.sqrt((mu[i:j]**2).mean())),20*np.log10(np.sqrt((fxd[i:j]**2).mean())),np.abs(fxd[i:j]).max()))
