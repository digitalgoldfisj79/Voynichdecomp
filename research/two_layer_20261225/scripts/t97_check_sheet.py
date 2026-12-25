"""T97: reads ONLY the printed sheet, works it with simulated dice, and compares vord for vord with the frozen T96 program on the same dice; then reads back by the printed rule."""
import re,html,random,collections,sys,io,contextlib
B='/home/claude/fresh_20261223/'; A,K=(open(B+f'handtrial_v3/project/{n}.dc.html').read() for n in('Main','Back'))
strip=lambda c:html.unescape(re.sub('<[^>]+>','',c)).strip(); cells=lambda r:re.findall(r'<t[hd][^>]*>(.*?)</t[hd]>',r,re.S); tabs=lambda h:[[cells(r) for r in re.findall(r'<tr.*?</tr>',t,re.S)] for t in re.findall(r'<table.*?</table>',h,re.S)]
TA,TB=tabs(A),tabs(K); word=lambda c:strip(re.sub(r'<span class="g2">.*?</span>','',c)); T1={}; EN={}
for tb in TB[:3]:
    for r in tb[1:]: n=int(strip(r[0])); T1[n]=dict(w=word(r[1]),s=strip(r[2]),whole=len(r)==4,y=strip(r[3]) if len(r)==5 else '',o=strip(r[4]) if len(r)==5 else ''); EN[n]=re.search(r'<span class="g2">(.*?)</span>',r[1]).group(1)
N=len(T1); FI={w:int(n) for w,n in re.findall(r'<div><span style="width: 86px">(.*?)</span><b>(\d+)</b></div>',K)}; FI={html.unescape(a):b for a,b in FI.items()}; assert all(FI[t['w']]==n for n,t in T1.items()),'finder'
key=['y','n','r','l','other','line','para']; F={}
for i,r in enumerate(TA[0][1:]): F[(key[i//2],'e' if i%2==0 else 'rest')]=[strip(x).replace('–','') for x in r[2:]]
m=re.search(r'Its ending is always <b>(\w+)</b>.*?<b>(\w+)</b> after y, <b>(\w+)</b> after other',A,re.S); FIL=dict(s=m[1],y=m[2],o=m[3],whole=False)
P=[strip(r[1]).split(', ') for r in TB[3][1:5]]; print('lines',N,'finder words',len(FI),'filler',FIL,'passage',[len(x) for x in P])
rowof=lambda w:w[-1] if w[-1] in 'ynrl' else 'other'; IW={t['s'] for t in T1.values() if t['whole']}
def scribe(lines,R,sizes=None,c=None):
    """sizes: places per line as the program has them (a filler may open the next line); without sizes, as printed (a filler ends the line)"""
    it=iter([w for l in lines for w in l]); out=[]; said=[]; owe=False
    for a in range(len(sizes or lines)):
        prev=None;pf=ps=None;L=[];S=[];left=0 if sizes else len(lines[a])
        while (len(L)<sizes[a]) if sizes else (left or owe):
            fil=owe;owe=False
            if fil: t=FIL;q=None
            else: q=next(it);left-=1;n=FI[q];n=n%N+1 if prev and re.search('[ktpf]',prev) else n;t=T1[n]
            if t['whole']: w=t['s'];pf=ps='d' if w=='daiin' else None
            else:
                while True:
                    d=(R.randint(1,6),R.randint(1,6));tab=lambda r:F[(r,'e' if t['s'][0]=='e' else 'rest')][sum(d)-2]
                    if prev is None: f=p1=tab('para' if a==0 else 'line');k='first'
                    elif d[0]==d[1]<=3 and pf is not None: f=pf;p1=ps;k='repeat'
                    elif d[0]>=5 and (t['y'] if prev.endswith('y') else t['o']): f=p1=(t['y'] if prev.endswith('y') else t['o']).replace('–','');k='usual'
                    elif d[0]<=3 and d[1]==6 and ps: p1=tab(rowof(prev));f=p1+ps;k='double'
                    else: f=p1=tab(rowof(prev));k='table 2'
                    w=f+t['s']
                    if w not in IW: break
                    if c is not None: c['thrown again']+=1
                pf,ps=f,p1;owe=sum(d)==7 and not fil
                if c is not None: c[k]+=1
            if c is not None: c['vords']+=1;c['filler']+=fil;c['whole']+=t['whole'];c['moved down']+=bool(q and prev and re.search('[ktpf]',prev))
            L.append(w);S.append(q);prev=w
        out.append(L);said.append(S)
    return out,said
def read(L):
    o=[];prev=None
    for v in L:
        s=v
        if v not in IW: m=max([x.end() for x in re.finditer('ch|sh|k|t|p|f',v)],default=0);s=v[next(i for i in range(m,len(v)) if v[i] in 'aoey'):]
        if s==FIL['s'] and v not in IW: o.append(None)
        else: n=next(n for n,t in T1.items() if t['s']==s and t['whole']==(v in IW));n=(n-2)%N+1 if prev and re.search('[ktpf]',prev) else n;o.append(T1[n]['w'])
        prev=v
    return o
c=collections.Counter();ok=n=0
norm=lambda S:[None if x is None else T1[FI[x]]['w'] for x in S]
for sd in range(500):
    W,S=scribe(P,random.Random(sd),c=c)
    for a,b in zip(W,S): r=read(a);ok+=sum(x==y for x,y in zip(r,norm(b)));n+=len(b)
print('worked 500 times by the printed sheet; read back',ok,'of',n,'|',{k:f'{v/c["vords"]:.1%}' for k,v in c.items()})
ex=[[strip(x) for x in r] for r in TA[1][1:]]; print('worked example reads back',read([r[-1] for r in ex])==[None if r[0]=='(filler)' else r[0] for r in ex])
# the frozen program, same dice
sys.argv=['x','herbalA','rule=tall1']
src=open(B+'scripts/t96_ours.py').read(); src=src[:src.index("os.makedirs(BASE + 'work/t96_txt'")]
G={'__name__':'prog'}
with contextlib.redirect_stdout(io.StringIO()): exec(src,G)
import pickle; l1,l2,u2,fx,PL,CN=pickle.load(open(B+'work/t96_pk/tables_herbalA@tall1_medium78_f1_final.pkl','rb')); same=tot=0; en=lambda q:EN[FI[q]]
long=[w for l in P for w in l]
for sd in range(500):
    R=random.Random(9000+sd); items=[R.choice(long) if R.random()<.5 else T1[R.randint(1,N)]['w'] for _ in range(60)]; sizes=[9,8,10,9]
    mine,_=scribe([items],random.Random(sd),sizes); G['rng']=random.Random(sd); G['PL']=PL; st=collections.Counter(); st['owe']=0
    Pg,_=G['write13']([('f1r',[(i==0,['x']*k) for i,k in enumerate(sizes)])],[[en(q) for q in items]],l1,l2,u2,fx,st); a=[w for l in mine for w in l]; b=[w for l in Pg[0] for w in l]; same+=sum(x==y for x,y in zip(a,b)); tot+=len(b)
print('printed sheet against the frozen program on the same dice:',same,'of',tot,'vords identical')
