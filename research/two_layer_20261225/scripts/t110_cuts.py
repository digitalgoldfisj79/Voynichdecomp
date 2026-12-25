"""T110: a German word cut into opening + ending, middle dropped; four checks"""
src=open('/home/claude/fresh_20261223/scripts/t109_units.py').read().split("\nif __name__")[0]; exec(src)
import itertools
def norm(x):
    x=re.sub(r'^v(?=[^aeiouy]|$)','u',x); return re.sub(r'^j(?=[^aeiouy])','i',x)
OP={'first letter':lambda x:x[:1],'first two':lambda x:x[:2],'before first vowel':lambda x:re.match(f'[^{V}]*',x).group(0) or '-','up to first vowel':lambda x:(re.match(f'[^{V}]*[{V}]+',x) or re.match('.*',x)).group(0)}
EN={'last letter':lambda x:x[-1:],'last two':lambda x:x[-2:],'from last vowel':lambda x:(re.search(f'[{V}]+[^{V}]*$',x) or re.search('.$',x)).group(0)}
VER=[(st,o,e) for st in('every word','content words') for o in OP for e in EN]
def stream(T,st):
    out=[]
    for l,p,a in T:
        x=re.sub('[^a-z]','',a.lower().replace('$','s'))
        if x and not p.startswith('$') and re.search(r'\w',a) and (st=='every word' or con(p)): out.append(norm(x))
    return out
def H(c): v=np.array(list(c.values()),float); v/=v.sum(); return -(v*np.log2(v)).sum()
def mi(P): return H(collections.Counter(a for a,_ in P))+H(collections.Counter(b for _,b in P))-H(collections.Counter(P))
nrg=random.Random(110)
def tie(P,R=12):
    a=[x for x,_ in P]; b=[y for _,y in P]; z=[]
    for _ in range(R): nrg.shuffle(b); z.append(mi(list(zip(a,b))))
    return mi(P)-float(np.mean(z))
pad=lambda c: np.pad(c,(0,max(0,1500-len(c))))[:1500]
def four(P): return dict(f=pad(curve([a for a,_ in P])),e=pad(curve([b for _,b in P])),tie=tie(P),wh=len(set(P)))
def win(L,k=2):
    m=len(L)//N; return [L[i*N:(i+1)*N] for i in ([0] if m==1 else [0,m-1][:k])] if m else []
if __name__=='__main__':
    BK=[k for k in OK if len(S[k])>2500]; D={}
    for k in BK:
        for st in('every word','content words'):
            for j,W in enumerate(win(stream(S[k],st))):
                for s_,o,e in VER:
                    if s_==st: D[(st,o,e),k,j]=four([(OP[o](x),EN[e](x)) for x in W])
    pickle.dump(D,open(B+'work/t110_german.pkl','wb')); print('books',len(BK),'samples',len(D))
