import glob,re,collections,numpy as np,random
B='/home/claude/fresh_20261223/'; END=re.compile(r'^(.*(?:cth|ckh|cph|cfh|ch|sh|k|t|p|f))?([^aeoy]*)(.*)$')
def end(w): m=END.match(w); r=(m.group(3) or w); return r
def mi(L):
    J=collections.Counter((a,b) for l in L for a,b in zip(l,l[1:])); n=sum(J.values()); A=collections.Counter(); C=collections.Counter()
    for (a,b),k in J.items(): A[a]+=k; C[b]+=k
    return sum(k/n*np.log2(k*n/A[a]/C[b]) for (a,b),k in J.items())
def net(p):
    L=[[end(w) for w in l.split()] for l in open(p)]; t=[]
    for i in range(60): t.append(mi([random.sample(l,len(l)) for l in L]))
    return mi(L)-np.mean(t),np.std(t)
random.seed(95)
for s in('herbalA','bathing','herbalB','stars','pharma'):
    a,b=net(B+f'work/t95_txt/manuscript{s} - 00.txt'); x=[net(p)[0] for p in sorted(glob.glob(B+f'work/t95_txt/{s}@medium78_h5t6_single_f1_w2_final - 0*.txt'))]; print(f"{s:8s} manuscript {a:+.4f} bits (null SD {b:.4f}, ratio {a/b:.1f}) | build {np.mean(x):+.4f} (SD {np.std(x,ddof=1):.4f}, {len(x)} texts)")
