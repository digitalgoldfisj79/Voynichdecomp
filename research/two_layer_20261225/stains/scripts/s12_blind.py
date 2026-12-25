"""T143: a shuffled, unlabelled set of quire 20's stains, and a trap set from the same pages with no stain. -> blind/send, blind/keep"""
import sys,json,secrets,hashlib,csv,numpy as np,cv2; sys.path.insert(0,'/home/claude/stains/scripts'); from s8_straight import edges,P,B; from PIL import Image,ImageDraw,ImageFont
from scipy.stats import spearmanr
PG=[f'{n}{s}' for n in(103,104,105,106,107,108,111,112,113,114,115) for s in 'rv']; ix={p['label']:p for p in P}
def cut(l,top,x=(.215,.625),hgt=.385,W=1200):
    """page straightened to its own edges, turned to the recto view, ink lifted, parchment brought to one colour"""
    a=cv2.imread(B+f"ext_yale/img/{ix[l]['i']:03d}.jpg"); H,w=a.shape[:2]; h=int(H*.20); s=a[:,::-1] if l.endswith('v') else a; s=np.ascontiguousarray(s)
    c0=cv2.morphologyEx(s[:h],cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(13,13))); L=cv2.cvtColor(cv2.GaussianBlur(c0,(0,0),3),cv2.COLOR_BGR2LAB).astype(np.float32)[...,0].copy(); t,gx,ox=edges(L,h,w)
    if ox-gx<.7*w: gx,ox=int(.05*w),int(.93*w)
    pw=ox-gx; X=np.linspace(gx+x[0]*pw,gx+x[1]*pw,int(W*(x[1]-x[0])),dtype=np.float32); Y=np.linspace(top*pw,(top+hgt)*pw,int(W*hgt),dtype=np.float32); mx=np.repeat(X[None],len(Y),0); my=np.polyval(t,X)[None].astype(np.float32)+Y[:,None]
    r=cv2.remap(s,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE); r=cv2.morphologyEx(r,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(13,13))); r=cv2.GaussianBlur(r,(0,0),4.5); q=cv2.cvtColor(r,cv2.COLOR_BGR2LAB).astype(np.float32)
    m=q[...,0]>np.percentile(q[...,0],45); q[...,0]=np.clip((q[...,0]-np.median(q[...,0][m]))*3+212,0,255)
    for k in(1,2): q[...,k]=np.clip((q[...,k]-np.median(q[...,k][m]))*3+(130 if k==1 else 134),0,255)
    return cv2.cvtColor(q.astype(np.uint8),cv2.COLOR_LAB2BGR)
def codes(n):
    A='ABCDEFGHJKLMNPQRSTUVWXYZ'; o=list(A[:n]); 
    for i in range(n-1,0,-1): j=secrets.randbelow(i+1); o[i],o[j]=o[j],o[i]
    return o
def sheet(T,cd,out,cols=4,w=400):
    f=ImageFont.truetype([x for x in __import__('glob').glob('/usr/share/fonts/**/*.ttf',recursive=True) if 'DejaVuSans-Bold' in x or 'LiberationSans-Bold' in x][0],30); d=dict(zip(cd,T)); ks=sorted(cd); h=int(T[0].shape[0]*w/T[0].shape[1]); rows=-(-len(ks)//cols); im=Image.new('RGB',(cols*(w+14)+14,rows*(h+54)+14),(255,255,255)); dr=ImageDraw.Draw(im)
    for i,k in enumerate(ks): x,y=14+(i%cols)*(w+14),14+(i//cols)*(h+54); dr.text((x+4,y),k,font=f,fill=(0,0,0)); im.paste(Image.fromarray(cv2.resize(d[k],(w,h),interpolation=cv2.INTER_AREA)[:,:,::-1]),(x,y+38))
    im.save(out); print(out,im.size)
if __name__=='__main__':
    S=[cut(l,.030) for l in PG]; N=[cut(l,.62) for l in PG]      # stain; and mid-page, same width, no stain
    # anything but the stain that runs with the order? simple figures of each picture against the page order
    for nm,T in(('stain set',S),('trap set',N)):
        q=[cv2.cvtColor(t,cv2.COLOR_BGR2LAB).astype(float) for t in T]; print(nm,'correlation with page order: '+', '.join('%s %.2f'%(n,spearmanr(range(len(T)),v)[0]) for n,v in(('lightness',[x[...,0].mean() for x in q]),('red-green',[x[...,1].mean() for x in q]),('yellow-blue',[x[...,2].mean() for x in q]),('roughness',[x[...,0].std() for x in q]))))
    c1,c2=codes(22),codes(22); first=secrets.randbelow(2); a,b=('Set_1','Set_2') if first==0 else ('Set_2','Set_1')
    sheet(S,c1,f'blind/send/{a}.png'); sheet(N,c2,f'blind/send/{b}.png')
    key=dict(stain_set=a,trap_set=b,stain=dict(zip(c1,PG)),trap=dict(zip(c2,PG)),salt=secrets.token_hex(16)); t=json.dumps(key,indent=1); open('blind/keep/KEY.json','w').write(t); print('sha256 of the key',hashlib.sha256(t.encode()).hexdigest())
