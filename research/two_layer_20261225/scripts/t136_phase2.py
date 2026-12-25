"""T136 phase 2: the locked instrument on the manuscript, once. Writes T136_fair_test.csv and T136_verdicts.csv"""
import json,re,csv,sys,numpy as np; sys.path.insert(0,'/home/claude/fresh_20261223/scripts'); import t136_fair as F
from multiprocessing import Pool
OK=re.compile('[a-wyz]+'); cl=lambda b:[[[w for w in l if OK.fullmatch(w)] for l in p] for p in b]; S='/home/claude/sim/test/'; X={}
a=json.load(open(F.B+'work/t134_books.json')); n=json.load(open(S+'t125_books.json')); ms=cl(json.load(open(S+'t121_ms.json'))['pages']); ref=F.Ref(ms)
SETS={'one sheet':a['ONE'],'Naibbe published':n['published'],'Naibbe A recipe':n['hisA'],'Naibbe refitted':n['refit'],'nine sheets':a['S'],'two sheets':a['TWO'],'dealt by place':a['byplace']}
def job(x): k,i=x; return F.measure(cl(SETS[k][i]),ref,None,i)
if __name__=='__main__':
    J=[(k,i) for k in SETS for i in range(len(SETS[k]))]
    with Pool(2) as p: r=p.map(job,J,chunksize=2)
    V={k:np.array([v for (q,_),v in zip(J,r) if q==k]) for k in SETS}; m=np.array(F.measure(ms,ref)); s=F.unit(ms,ref); json.dump(dict(m=m.tolist(),s=s.tolist(),V={k:v.tolist() for k,v in V.items()}),open(F.B+'work/t136_manuscript.json','w'))
    rows=[['measure','family','manuscript','unit']+[y for k in SETS for y in (k,k+' SD',k+' units off')]]
    print('measure'.ljust(18),'manuscript unit  |',' '.join(k.rjust(16) for k in SETS))
    for j,nm in enumerate(F.NAMES):
        print(nm.ljust(18),f'{m[j]:8.3f} {s[j]:7.4f} |',' '.join(f'{V[k][:,j].mean():7.3f}({V[k][:,j].std(ddof=1):.3f})'.rjust(16) for k in SETS)); rows.append([nm,F.FAM[j],round(m[j],5),round(s[j],5)]+[y for k in SETS for y in (round(V[k][:,j].mean(),5),round(V[k][:,j].std(ddof=1),5),round(float(np.abs(V[k][:,j]-m[j]).mean()/s[j]),2))])
    csv.writer(open(F.B+'T136_fair_test.csv','w')).writerows(rows); out=[['ours','against','wins','losses','level','verdict']+F.NAMES]
    for q in ('one sheet','two sheets','nine sheets'):
        for k in ('Naibbe published','Naibbe A recipe','Naibbe refitted','dealt by place'):
            w,l,v,g,sd=F.compare(m,s,V[q],V[k]); out.append([q,k,w,l,16-w-l,F.verdict(w,l)]+[int(x) for x in v]); print(f'{q} against {k}: wins {w} losses {l} {F.verdict(w,l)}  ',' '.join(f"{n_}{'+' if x>0 else '-'}" for n_,x in zip(F.NAMES,v) if x))
    csv.writer(open(F.B+'T136_verdicts.csv','w')).writerows(out)
    print('within 2 units of the manuscript:',{k:int((np.abs(V[k]-m).mean(0)<=2*s).sum()) for k in SETS})
