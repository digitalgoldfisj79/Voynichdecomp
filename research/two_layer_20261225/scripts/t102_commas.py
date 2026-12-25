"""T102 second bound: ZL3b's doubtful spaces (commas) read as no space. Same folios, paragraph text."""
import os,sys; NAME_=sys.argv[1]
src=open('/home/claude/fresh_20261223/scripts/t102_t96check.py').read().split("a,b=order(MSB,0)")[0]; exec(src)
_PG2=_PG
def text2(join): return [[[p for s in lo['segs'] for w in s for p in ([w.replace(',','')] if join else w.split(',')) if p] for lo in _PG2[f]['loci'] if lo['type']=='P'] for f,_ in ALLP]
S,J=text2(0),text2(1); same=[l for p in S for l in p]==[[w for w in l] for p in MSB for l in p]; n=lambda W:sum(len(l) for p in W for l in p)
pc=lambda W:np.mean([not whole(w) for p in W for l in p for w in l if re.fullmatch('[a-wyz]+',w)]); H={0:[0,0],1:[0,0]}
for p in (_PG2[f] for f,_ in ALLP):
    for lo in p['loci']:
        if lo['type']!='P': continue
        for s in lo['segs']:
            fl=[(x,i>0) for w in s for i,x in enumerate(w.split(','))]
            for (a,_),(b,c) in zip(fl,fl[1:]):
                if re.fullmatch('[a-wyz]+',a) and re.fullmatch('[a-wyz]+',b): k=int(not(whole(a) and whole(b))); H[k][int(c)]+=1
q=lambda W,o:order(W,o,60); a,b,c=q(S,0),q(J,0),q(J,1)
print(f"{NAME_:8s} same as my text {same} | vords {n(S)} -> {n(J)} joined | bare pieces {pc(S):.0%} -> {pc(J):.0%} | spaces that are doubtful: beside a bare piece {H[1][1]/sum(H[1]):.0%}, between whole vords {H[0][1]/sum(H[0]):.0%} | order all: split {a[0]:+.3f} joined {b[0]:+.3f} (SD {b[1]:.3f}) | joined, whole only {c[0]:+.3f} (SD {c[1]:.3f})")
