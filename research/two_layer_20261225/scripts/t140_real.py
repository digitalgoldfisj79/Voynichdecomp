"""T140: power on each block's own layout, then the manuscript. usage: power | open"""
import sys; sys.path.insert(0,'/home/claude/fresh_20261223/scripts'); import t140_arrow as T; from t140_arrow import *
from multiprocessing import Pool
BL={'Early plants':block(('H','A','1'),lambda s:s[0] in 'ABCDEFG'),'Baths':block(('B','B','2')),'Stars':block(('S','B','3'))}
STK=[w for p in BL['Stars'].values() for _,l in p for w in l]
def bysheet(pg):
    sh=sorted({k[1] for k in pg},key=lambda x:min(k[0] for k in pg if k[1]==x)); od=[k for x in sh for k in sorted(pg) if k[1]==x]; return {(i,k[1]):pg[k] for i,k in enumerate(od)}
def pw(a):
    n,c,s,how=a; rng=np.random.default_rng([1400,s,c,len(n),len(how)]); lay=BL[n]
    if how=='sheet by sheet':      # written a sheet at a time, sheets in their bound order
        sh=sorted({k[1] for k in lay},key=lambda x:min(k[0] for k in lay if k[1]==x)); od=[k for x in sh for k in sorted(lay) if k[1]==x]; q={(i,k[1]):lay[k] for i,k in enumerate(od)}; g=writer(q,c/100,rng,STK); pg={k:g[i,k[1]] for i,k in enumerate(od)}
    else: pg=writer(lay,c/100,rng,STK)
    r=between(pg,200,s); r2=between(bysheet(pg),200,s); return n,c,how,r['z'][1],r['z'][0],r2['z'][1]
if __name__=='__main__':
    if sys.argv[1]=='power':
        A=[(n,c,s,h) for n in BL for c in(100,50) for h in('page by page','sheet by sheet') for s in range(10)]
        with Pool(2) as p: R=p.map(pw,A,chunksize=1)
        for n in BL:
            for h in('page by page','sheet by sheet'):
                for c in(100,50): q=np.array([r[3] for r in R if r[0]==n and r[1]==c and r[2]==h]); q2=np.array([r[5] for r in R if r[0]==n and r[1]==c and r[2]==h]); print(f'{n:13s} written {h:15s} {c:3d}% copied | read page by page {np.median(q):.1f}, seen {(q>=2).sum()}/10 | read sheet by sheet {np.median(q2):.1f}, seen {(q2>=2).sum()}/10')
        pickle.dump(R,open(W+'power.pkl','wb'))
    else:
        rows=[]
        for n,pg in BL.items():
            b=between(pg,2000,1); i=inside(pg,1000,1); print(n,len({k[1] for k in pg}),'sheets',len(pg),'sides',b['n'],'deals')
            for lab,j in(('slope',0),('arrow between sheets',1)): rows.append([n,lab,*[round(x,4) for x in(b['obs'][j],b['mean'][j],b['sd'][j])],round(b['z'][j],2),round(b['best'][j],3)]); print('  ',rows[-1])
            b2=between(bysheet(pg),2000,1); rows.append([n,'arrow, read sheet by sheet',*[round(x,4) for x in(b2['obs'][1],b2['mean'][1],b2['sd'][1])],round(b2['z'][1],2),round(b2['best'][1],3)]); print('  ',rows[-1])
            rows.append([n,'arrow inside the page',*[round(x,4) for x in(i['obs'],i['mean'],i['sd'])],round(i['z'],2),'']); print('  ',rows[-1])
        csv.writer(open(B+'T140_arrow.csv','w')).writerows([['block','figure','bound order','other orders, mean','other orders, SD','ratio','share of other orders that do as well']]+rows)
