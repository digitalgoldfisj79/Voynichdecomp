import json
src=open('mix.py').read(); exec(src[src.index('CUTS='):src.index('S=dict')])
W=json.load(open('vo_words2.json')); L=[]
for (a,b),t in zip(CUTS,AT):
    q=[w for w in W if a-.05<=w[1]<=b]; cur=[]
    for i,w in enumerate(q):
        cur.append(w); txt=' '.join(x[0] for x in cur); end=w[0][-1] in '.?!:' ; nxt=q[i+1] if i+1<len(q) else None
        if nxt is None or end and len(txt)>14 or (w[0][-1]==',' and len(txt)>38) or len(txt)>62: L.append([cur[0][1]-a+t,cur[-1][2]-a+t+.25,txt]); cur=[]
for x,y in zip(L,L[1:]): x[1]=min(max(x[1],x[0]+1.1),y[0]-.04)
M=[]
for c in L:
    if M and len(c[2].split())<2: M[-1][1]=c[1]; M[-1][2]+=' '+c[2]
    else: M.append(c)
L=M
f=lambda s:'%02d:%02d:%02d,%03d'%(s//3600,s//60%60,s%60,round(s%1*1000)%1000)
def wrap(t):
    if len(t)<=42: return t
    w=t.split(); best=min(range(1,len(w)),key=lambda i:abs(len(' '.join(w[:i]))-len(' '.join(w[i:])))); return ' '.join(w[:best])+'\n'+' '.join(w[best:])
open('film.srt','w').write('\n'.join(f'{i+1}\n{f(a)} --> {f(b)}\n{wrap(t)}\n' for i,(a,b,t) in enumerate(L)))
