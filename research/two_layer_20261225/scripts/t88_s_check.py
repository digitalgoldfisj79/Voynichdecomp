"""T88 check: is the lone s of herbal A set off by certain spaces, or only by doubtful ones (comma in ZL3b)?"""
import sys, collections
exec(open('/home/claude/fresh_20261223/scripts/t82_a74.py').read().split("os.makedirs(BASE + 'work/t74_txt'")[0])
import inspect
pages=parse() if not inspect.signature(parse).parameters else parse(ZLF); fol=[f for f,_ in ALLP]; c=collections.Counter(); pos=collections.Counter(); nx=collections.Counter(); hosts=collections.Counter()
for f in fol:
    for lo in pages[f]['loci']:
        if lo['type']!='P': continue
        L=[]
        for s in lo['segs']:
            for w in s:
                p=[x for x in w.split(',') if x]
                for i,x in enumerate(p): L.append((x,i>0,i<len(p)-1))
        for i,(x,a,b) in enumerate(L):
            if x=='s':
                c['doubtful space on a side' if a or b else 'certain spaces both sides']+=1; pos['first' if i==0 else 'last' if i==len(L)-1 else 'inside']+=1
                if i+1<len(L): nx[L[i+1][0]]+=1
print(sum(c.values()),dict(c),'| place in line',dict(pos),'| next vord',nx.most_common(8))
