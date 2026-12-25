"""J of the comparison texts on one section, same yardsticks. usage: t112_base8.py SEC"""
import os,sys; A_=list(sys.argv); sec=A_[1]; os.environ['SECN']=sec
src=open('/home/claude/fresh_20261223/scripts/t112_gen8.py').read().split("\nif __name__")[0].replace("ARGV=list(sys.argv)","ARGV=['x','%s','x']"%sec); exec(src)
def rd(p):
    L=[l.split() for l in open(p).read().split('\n')]; o=[];i=0
    for pg in C.PG: o.append(L[i:i+len(pg)]); i+=len(pg)
    return o
old='work/t108_txt/%s@own - *.txt' if sec in('herbalB','stars','bathing') else 'work/t103_txt/%s@across_any1 - *.txt'; R={}
for k,pt in(('old best',old),('Naibbe his','work/t90_txt/%s_his - *.txt'),('Naibbe refitted','work/t90_txt/%s_refit - *.txt')):
    T=[rd(p) for p in sorted(glob.glob(BASE+pt%sec))[:5]]; c=np.mean([total(C.z(W)[0]) for W in T]); n=np.mean([total(NV.z(W)) for W in T]); g=np.linalg.norm(np.mean([(lens(W)-LM)/LU for W in T],0)); R[k]=(round((c+n)/2+.5*g,2),round(c,2),round(n,2),round(g,2)); print(sec,k,'J',R[k][0],'card',R[k][1],'naive',R[k][2],'len',R[k][3])
pickle.dump(R,open(BASE+f'work/t112_base8_{sec}.pkl','wb'))
