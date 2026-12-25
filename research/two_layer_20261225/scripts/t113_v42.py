import sys,glob,collections,pickle,numpy as np
B='/home/claude/fresh_20261223/'; sys.path.insert(0,B+'scripts'); import t95_table as T_
def load(root,pat):
    V=collections.defaultdict(list)
    for p in glob.glob(B+root+'/*/r?/metrics.csv'):
        for x,r in T_.rd(p).items():
            if '@'+pat in x: s,t=x.split(' - ')[0].split('@'); V[s,t].append(T_.v(r)/T_.sd-T_.M[s])
    return V
V=load('work/t113_42','q'); V.update(load('work/t112_42','Qwin'))
if __name__=='__main__':
    R={}
    for s in('herbalA','pharma','herbalB','stars','bathing'):
        o=[]
        for t in('qwhole','qhalves','Qwin'): x=np.linalg.norm(np.array(V[s,t]),axis=1); R[s,t]=x; o.append(f"{t} {x.mean():.2f} ({x.std(ddof=1):.2f}) n{len(x)}")
        n=min((T_.D['T90 his'][s],T_.D['T90 refit'][s]),key=np.mean); a,b=R[s,'qhalves'],R[s,'Qwin']; print(s,' | '.join(o),'| nearer Naibbe',round(np.mean(n),2),'| ours minus Quimpu halves in SDs',round((b.mean()-a.mean())/np.hypot(a.std(ddof=1),b.std(ddof=1)),1))
        m=np.mean(V[s,'qhalves'],0); print('    Quimpu halves, worst:',[(T_.K[i],round(float(m[i]),2)) for i in np.argsort(-abs(m))[:5]])
    pickle.dump(R,open(B+'work/t113/v42.pkl','wb'))
