"""T101: how near do the endings and fronts of each arm come to the section's unseen half? JS distance in bits, no 42 measures."""
import sys,glob,re,collections,pickle,io,contextlib,os,numpy as np
os.environ['SECN']='herbalB'
with contextlib.redirect_stdout(io.StringIO()): exec(open('/home/claude/fresh_20261223/scripts/t90_a74.py').read().split("os.makedirs(BASE + 'work/t74_txt'")[0])
def P(path):
    e=collections.Counter();f=collections.Counter()
    for w in open(path).read().split():
        a,b=split(w)
        if b: e[b]+=1; f[a or '-']+=1
    return e,f
def js(a,b):
    n,m=sum(a.values()),sum(b.values()); d=0
    for k in set(a)|set(b): p,q=a[k]/n,b[k]/m; r=(p+q)/2; d+=(p*np.log2(p/r) if p else 0)/2+(q*np.log2(q/r) if q else 0)/2
    return d
A=['own_012','rank_000','rank_012','match_012','match_021','match_102','match_120','match_201','match_210','match_ownfronts_012','list_strip_012','list_ownfronts_012','list_reorder_012','list_own_012']; S=['herbalB','stars','bathing']; MS={s:P(BASE+f'work/t101_txt/manuscript{s} - 00.txt') for s in S}; OUT={}
print('endings | fronts, distance from the section itself; in brackets: is it the nearest of the three sections?')
for a in A:
    o=[]
    for s in S:
        T=[P(p) for p in sorted(glob.glob(BASE+f'work/t101_txt/{s}@{a} - *.txt'))]; e=[js(t[0],MS[s][0]) for t in T]; f=[js(t[1],MS[s][1]) for t in T]; near=np.mean([min(S,key=lambda z:js(t[0],MS[z][0]))==s for t in T]); OUT[(a,s)]=(np.mean(e),np.std(e,ddof=1),np.mean(f)); o.append(f"{s} {np.mean(e):.3f} ({np.std(e,ddof=1):.3f}) [{near:.0%}] | {np.mean(f):.3f}")
    print(f"{a:22s}",'   '.join(o),f"  mean endings {np.mean([OUT[(a,s)][0] for s in S]):.3f}")
pickle.dump(OUT,open(BASE+'work/t101_shape.pkl','wb'))
