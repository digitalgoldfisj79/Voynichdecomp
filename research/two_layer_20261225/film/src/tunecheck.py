import numpy as np,soundfile as sf,re
src=open('score.py').read(); a=src.index('LY='); b=src.index("if __name__=='__main__' and"); exec(src[a:b])
x,r=sf.read('music.wav',dtype='float32'); x=x.mean(1)
def chk(t0,q,b0,b1,nm):
    ok=n=0; bad=[]
    for bt,d,m in T:
        if b0<=bt<b1:
            t=t0+q*(bt-b0 if nm=='v3' else bt); s=x[int((t+.06)*r):int((t+q*d*.95)*r)]; F=np.abs(np.fft.rfft(s*np.hanning(len(s)),1<<17)); f=np.fft.rfftfreq(1<<17,1/r); c=np.arange(62,80); e=[F[(f>440*2**((k-69-.4)/12))&(f<440*2**((k-69+.4)/12))].max() for k in c]; k=c[int(np.argmax(e))]; n+=1; ok+=k==m; bad+=[] if k==m else [(bt,m,int(k))]
    print(nm,'tune note strongest in its range:',ok,'of',n,bad[:10])
chk(1.4,.4,0,142,'v1'); chk(66.9,.4,0,142,'v2'); chk(130.0,.449,54,132,'v3')
