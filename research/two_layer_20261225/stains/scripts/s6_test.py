"""T142: is today's order the order at the time of the spills? -> out/*.csv, work/like.npz"""
import numpy as np,json,re,csv,itertools
from scipy.stats import spearmanr
B='/home/claude/stains/'; rng=np.random.default_rng(142); X0,X1,Y0,Y1=18,132,4,34
def prep(n):
    z=np.load(B+f'work/maps_{n}.npz'); D,K,lab=z['D'].astype(np.float32),z['K'],[str(x) for x in z['lab']]; clean=[i for i,l in enumerate(lab) if 53<=int(l[:-1])<=84 and int(l[:-1]) not in range(65,74)]; m=np.array([np.where(K[i],D[i],np.nan) for i in clean]); base=np.nan_to_num(np.nanmean(m,0)); return D-base,K,{l:i for i,l in enumerate(lab)}
def like(D,K,i,j):
    a,ka=D[i][Y0:Y1,X0:X1],K[i][Y0:Y1,X0:X1]; best=-1
    for dy in range(-3,4):
        for dx in range(-8,9,1):
            b,kb=D[j][Y0+dy:Y1+dy,X0+dx:X1+dx],K[j][Y0+dy:Y1+dy,X0+dx:X1+dx]; k=ka&kb
            if k.sum()<1200: continue
            u,v=a[k]-a[k].mean(),b[k]-b[k].mean(); best=max(best,float(u@v/np.sqrt((u@u)*(v@v)+1e-9)))
    return best
Q={2:[(9,16),(10,15),(11,14),(13,)],3:[(17,24),(18,23),(19,22),(20,21)],4:[(25,32),(26,31),(27,30),(28,29)],5:[(33,40),(34,39),(35,38),(36,37)],6:[(41,48),(42,47),(43,46),(44,45)]}
def nested(sh): return [s[0] for s in sh]+[s[1] for s in sh[::-1] if len(s)>1]
def flat(sh): return [x for s in sh for x in s]
def run(n):
    D,K,ix=prep(n); G={'front':[l for l in range(6,52) if f'{l}r' in ix],'back':[l for l in range(93,116) if f'{l}r' in ix and f'{l}v' in ix]}; res={}
    for g,le in G.items():
        M={(a,b):like(D,K,ix[f'{a}v'],ix[f'{b}r']) for a in le for b in le}; res[g]=M; L=np.array([[M[a,b] for b in le] for a in le])
        # (1) rank of today's facing recto among all rectos of the stain, own leaf left out
        rk=[]; 
        for i in range(len(le)-1): o=[L[i,j] for j in range(len(le)) if j!=i]; rk.append(1+sum(x>L[i,i+1]+1e-12 for x in o))
        # (2) likeness by leaves apart (forward and back)
        ap=[(k,float(np.mean([L[i,j] for i in range(len(le)) for j in range(len(le)) if j-i==k]))) for k in(1,2,3,4,6,8,12,16) if k<len(le)]; own=float(np.mean(np.diag(L)))
        print(f'{n} edge, {g} stain: {len(le)} leaves | facing page today is the best match {sum(r==1 for r in rk)} times in {len(rk)}, in the best 3 {sum(r<=3 for r in rk)}, middle rank {np.median(rk):.0f} of {len(le)-1} | same leaf, front and back {own:.2f} | by leaves apart',' '.join(f'{k}:{v:.2f}' for k,v in ap)); res[g+'_rk']=dict(zip([f'{a}v' for a in le],rk))
        # order from the stain alone: leaves on a line by likeness (first axis of a neighbour graph)
        S=(L+L.T)/2; W=np.exp((S-1)/.12); np.fill_diagonal(W,0); d=W.sum(1); w,v=np.linalg.eigh(np.eye(len(le))-W/np.sqrt(d[:,None]*d[None])); f=v[:,1]/np.sqrt(d); r=spearmanr(f,range(len(le)))[0]; print('   leaves put in line by the stain alone: correlation with today\'s order %.2f'%abs(r)); res[g+'_line']=(le,f*np.sign(r))
    M=res['front']; tot=lambda o:sum(M[a,b] for a,b in zip(o,o[1:])); 
    today=[x for q in Q for x in nested(Q[q])]; t=tot(today); npair=len(today)-1; assert today==sorted(today)
    def deal(kind):
        if kind=='sheets moved inside their own quire, still nested': return [x for q in Q for x in nested([Q[q][i] for i in rng.permutation(4)] if q!=2 else [Q[2][i] for i in rng.permutation(3)]+[Q[2][3]])]
        if kind=='whole quires in another order': return [x for q in rng.permutation(list(Q)) for x in nested(Q[q])]
        if kind=='sheets one after another, unnested, any order in the quire': return [x for q in Q for x in flat([Q[q][i] for i in rng.permutation(len(Q[q]))])]
    out=[]
    for kind in('sheets moved inside their own quire, still nested','whole quires in another order','sheets one after another, unnested, any order in the quire'):
        v=np.array([tot(deal(kind)) for _ in range(2000)]); same=np.isclose(v,t); v=v[~same]; out.append([n,kind,round(t/npair,3),round(v.mean()/npair,3),round(v.std(ddof=1)/npair,4),round((t-v.mean())/v.std(ddof=1),1),round(v.max()/npair,3)]); print('  ',out[-1])
    un=[x for q in Q for x in flat(Q[q])]; print('   unnested, sheets in today\'s order: %.3f | unnested, best choice of all: %.3f | today nested %.3f'%(tot(un)/npair,sum(0 for _ in [0]) or out[-1][-1],t/npair)); return res,out
if __name__=='__main__':
    A=[]; R={}
    for n in('top','bot'): R[n],o=run(n); A+=o
    csv.writer(open(B+'out/T142_orders.csv','w')).writerows([['edge','other arrangement','today, mean likeness of facing pages','others, mean','others, SD','ratio','best of the others']]+A); import pickle; pickle.dump(R,open(B+'work/like.pkl','wb'))
