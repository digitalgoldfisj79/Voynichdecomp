"""load the VSCO-2 (CC0) samples, measure each one's true pitch and level, keep them as mono/stereo float arrays"""
import numpy as np,soundfile as sf,glob,os,pickle,sys
from scipy.signal import resample_poly
SR=48000; V='/home/claude/film/audio/vsco/'
def load(f):
    x,r=sf.read(f,always_2d=True,dtype='float32'); x=x[:,:2] if x.shape[1]>1 else np.repeat(x,2,1)
    if r!=SR: from math import gcd; g=gcd(SR,r); x=resample_poly(x,SR//g,r//g,axis=0).astype('float32')
    a=np.abs(x).max(1); i=np.argmax(a>a.max()*.02); return x[max(0,i-200):]
def f0(x,lo=30,hi=2200):
    m=x.mean(1); n=min(len(m),SR*2); s=int(.12*SR); m=m[s:s+int(.7*SR)]; m=m-m.mean(); N=1<<17; S=np.abs(np.fft.rfft(m*np.hanning(len(m)),N)); f=np.fft.rfftfreq(N,1/SR); best=0;bf=0
    c=np.exp(np.linspace(np.log(lo),np.log(hi),4000)); sc=np.zeros_like(c); L=np.log1p(S/S.max()*200)
    for h,w in zip(range(1,9),(1,.9,.8,.7,.55,.45,.4,.35)): sc+=w*np.interp(c*h,f,L)
    for h in (.5,1.5,2.5): sc-=.45*np.interp(c*h,f,L)
    b=c[np.argmax(sc)]; k=np.abs(f-b)<b*.03; return b
def note(n): return {'C':0,'D':2,'E':4,'F':5,'G':7,'A':9,'B':11}[n[0]]+12*(int(n[-1])+1)
if __name__=='__main__':
    sets={'harp':('Strings/Harp/*.wav',lambda b:b.split('_')[1]),'flute':('Woodwinds/Flute/susNV/*_v1_1.wav',lambda b:b.split('_')[2]),'flute3':('Woodwinds/Flute/susNV/*_v[23]_1.wav',lambda b:b.split('_')[2]),'viola':('Strings/Viola Section/susvib/*_v1_1.wav',lambda b:b.split('_')[2]),'cello':('Strings/Cello Section/susvib/*_v1_1.wav',lambda b:b.split('_')[1]),'organ':('Keys/Organ/Quiet/NT5_Man3*.wav',None)}
    out={}
    for k,(g,lab) in sets.items():
        L=[]
        for f in sorted(glob.glob(V+g)):
            x=load(f); p=f0(x); m=69+12*np.log2(p/440); L.append((m,x)); print(k,os.path.basename(f),'%.1fs'%(len(x)/SR),'measured midi %.2f'%m,'label',note(lab(os.path.basename(f))) if lab else '','peak %.3f'%np.abs(x).max())
        out[k]=L
    pickle.dump(out,open('samples.pkl','wb'))
