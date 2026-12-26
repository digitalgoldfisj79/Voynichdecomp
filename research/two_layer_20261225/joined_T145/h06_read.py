"""T145: does the one card read back? and what does it cost the scribe? 36 rows, 36 endings, half 0"""
from h05_more import *; from kp3 import shp,place
st=sources(); Y=kp4.Sys(st,V.H[0],rows=36,ne=36,places=36); good=bad=0; ex=C(); inv={p:{f:i for i,f in enumerate(Y.R[p][:len(Y.rows)])} for p in Y.R}; steps=C(); nv=0
for i in sorted(V.H[0]):
    s=SEC[i]; v=st[s]; a=random.Random(i).randrange(len(v)); fed=[]
    def feed():
        k=a
        while True: x=v[k%len(v)]; k+=1; yield x
    para=F.SIDES[i]['para']; out=kp4.write4(feed(),s,Y,para,kp.WD['free'][i],C()); want=Y.mean(feed(),s)
    for y,l in enumerate(out):
        for j,w in enumerate(l):
            m,k,rel=next(want); m=m if m in Y.ix else (m[0],m[1],''); pl=place(l[j-1] if j else '',j==0,para[y]); w2=re.sub('m$','r',w) if j==len(l)-1 and w[-1]=='m' else w; prev=l[j-1] if j else ''
            c=[(Y.rows[inv[pl][w2[:q]]],Y.E[shp(w2[:q])].index(w2[q:])) for q in range(len(w2)) if w2[:q] in inv[pl] and w2[q:] in Y.E[shp(w2[:q])]]
            ok=len(c)==1 and c[0]==(m,k); good+=ok; bad+=not ok; nv+=1
            if not ok: ex[(w2,len(c))]+=1
            steps['decisions']+=2+(rel!='')+(m[0] in 'KA'); steps['lookups']+=2+(m[0]=='K'); steps['spelled']+=m[0]=='S'; steps['decisions']+=2*(m[0]=='S')
print('vords',nv,'read back right',good,'wrong or two ways',bad,ex.most_common(8)); print({k:round(100*v/nv) for k,v in steps.items()}); print('card entries: fronts',len(Y.rows)*5,'endings',36*4,'words',sum(len(x) for x in Y.W['stars'].values()),'finer rhymes',len(Y.rh)); C2=[(m,[Y.R[p][i] for p in 'Lyno']) for i,m in enumerate(Y.rows[:8])]; [print(x) for x in C2]
