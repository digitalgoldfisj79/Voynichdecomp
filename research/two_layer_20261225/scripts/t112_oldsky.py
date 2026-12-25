import sys; sec='sky'; import os; os.environ['SECN']=sec
src=open('/home/claude/fresh_20261223/scripts/t112_gen9.py').read().split("\nif __name__")[0].replace("ARGV=list(sys.argv)","ARGV=['x','sky','x']"); exec(src)
def rd(p):
    L=[l.split() for l in open(p).read().split('\n')]; o=[];i=0
    for pg in C.PG: o.append(L[i:i+len(pg)]); i+=len(pg)
    return o
T=[rd(p) for p in sorted(glob.glob(BASE+'work/t112_txt/sky@Yold - *.txt'))]; Z=[C.z(W)[0] for W in T]; a=[total(z) for z in Z]; b=[total(NV.z(W)) for W in T]; m={q:np.mean([z[q] for z in Z]) for q in Z[0]}
print('sky old best card',np.mean(a).round(2),np.std(a,ddof=1).round(2),'within2',sum(abs(v)<=2 for v in m.values()),'naive',np.mean(b).round(2),np.std(b,ddof=1).round(2),[(q,round(float(v),1)) for q,v in sorted(m.items(),key=lambda x:-abs(x[1]))[:6]], 'lines ok',[sum(len(l) for pg in W for l in pg) for W in T][:2],sum(len(l) for pg in C.PG for l in pg))
