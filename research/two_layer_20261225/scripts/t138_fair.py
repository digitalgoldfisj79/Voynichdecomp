"""T138: the sixteen general measures of T136 (locked t136_fair.py) on the 1,000 books. -> work/t138/fair.json"""
import json,re,sys,glob,numpy as np; sys.path.insert(0,'/home/claude/fresh_20261223/scripts'); import t136_fair as F
from multiprocessing import Pool
OK=re.compile('[a-wyz]+'); cl=lambda b:[[[w for w in l if OK.fullmatch(w)] for l in p] for p in b]; ms=cl(json.load(open('/home/claude/sim/test/t121_ms.json'))['pages']); ref=F.Ref(ms)
def book(f):
    L=[l.split() for l in open(f).read().split('\n')[:len(F.LAY)]]; o=[]
    for r,l in zip(F.LAY,L):
        if r['line']=='1': o.append([])
        o[-1].append(l)
    return F.measure(cl(o),ref,None,int(f[-8:-4]))
if __name__=='__main__':
    fs=sorted(glob.glob('/tmp/t138/*.txt'))
    if len(sys.argv)>1: fs=fs[:int(sys.argv[1])]
    with Pool(2) as p: V=p.map(book,fs,chunksize=5)
    json.dump(dict(names=F.NAMES,ms=F.measure(ms,ref),V=V),open(F.B+'work/t138/fair.json','w')); print(len(V))
