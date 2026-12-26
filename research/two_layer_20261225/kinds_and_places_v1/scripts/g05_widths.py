"""T144: the writing space. Glyph widths and the space between vords by least squares from the word boxes (half 0 sides only); free width of every line from the
neighbouring lines' edges (never the line's own right end), less the gap a drawing makes. All in units of one page's mean glyph. -> work/widths.json"""
import json,re,sys,collections,numpy as np
B='/home/claude/fresh_20261223/'; sys.path.insert(0,B+'scripts'); import t136_fair as F
GL=re.compile('c[ktpf]h|[cs]h|[a-z]'); D=json.load(open('/home/claude/gen2/ext_boxes/voynichese-boxes.json'))['folios']; ms=json.load(open('/home/claude/sim/test/t121_ms.json'))['pages']; side=[None]*len(ms); k=-1
for r in F.LAY:
    if r['line']=='1': k+=1; side[k]=r['folio']
T='o a y e i n r l d s k t p f q m ch sh ckh cth cph cfh g'.split(); IX={g:i for i,g in enumerate(T)}
def lines(f):
    p=D.get(f)
    if not p: return None
    q=collections.defaultdict(list)
    for x,y,w,h,ln,t in p['boxes']:
        if ln: q[ln].append((x/1e4*p['cw'],w/1e4*p['cw'],y/1e4*p['ch'],t))
    return [sorted(q[i]) for i in sorted(q)]
X=[];Y=[];pg=[]; gaps=[]; S=[]; fo=[f for i,f in enumerate(side) if F.SIDES[i]['half']==0]
for f in fo:
    L=lines(f)
    if not L: continue
    b=[(w,t) for l in L for _,w,_,t in l if all(g in IX for g in GL.findall(t)) and re.fullmatch('[a-z]+',t)]
    if len(b)<20: continue
    s=np.median([w/len(GL.findall(t)) for w,t in b])
    for w,t in b:
        v=np.zeros(len(T)); 
        for g in GL.findall(t): v[IX[g]]+=1
        X.append(v); Y.append(w/s)
    for l in L:
        for a,c in zip(l,l[1:]): gaps.append((c[0]-a[0]-a[1])/s)
X=np.array(X);Y=np.array(Y); W=np.linalg.lstsq(np.vstack([X,.5*np.eye(len(T))]),np.r_[Y,.5*np.ones(len(T))],rcond=None)[0]; r=Y-X@W; print('words',len(Y),'share of width explained %.2f'%(1-r.var()/Y.var())); W=dict(zip(T,[round(float(x),2) for x in W])); print(W); gp=float(np.median([g for g in gaps if g<3])); print('space between vords, median %.2f glyphs'%gp)
wd=lambda t:sum(W.get(g,1.) for g in GL.findall(t)); out=[]; how=collections.Counter()
for i,f in enumerate(side):
    n=len(ms[i]); own=[sum(wd(w) for w in l)+gp*(len(l)-1) for l in ms[i]]; L=lines(f); ring=F.SIDES[i]['section'] in('Astronomy','Zodiac') or f.startswith('f86v') or f.startswith('fRos') or f=='f57v'
    if L and len(L)==n and not ring:
        b=[(w,t) for l in L for _,w,_,t in l]; s=np.median([w/max(1,len(GL.findall(t))) for w,t in b]); lo=[l[0][0]/s for l in L]; hi=[(l[-1][0]+l[-1][1])/s for l in L]; brk=[sum(max(0,(c[0]-a[0]-a[1])/s-3) for a,c in zip(l,l[1:])) for l in L]; fr=[]
        for j in range(n):
            nb=[q for q in range(max(0,j-2),min(n,j+3)) if q!=j]
            fr.append((max(hi[q] for q in nb)-min(lo[q] for q in nb)-brk[j]) if nb else own[j])
        how['from neighbouring lines']+=n
    elif ring: fr=own; how['ring or fold-out: length of the ring']+=n
    else:
        fr=[max([own[q] for q in range(max(0,j-2),min(n,j+3)) if q!=j] or [own[j]]) for j in range(n)]; how['boxes and lines do not pair: widest neighbour']+=n
    out.append([round(float(max(6,x)),1) for x in fr])
print(dict(how)); own=[sum(wd(w) for w in l)+gp*(len(l)-1) for p in ms for l in p]; fr=[x for p in out for x in p]; print('free width mean %.1f, written width mean %.1f, correlation %.2f'%(np.mean(fr),np.mean(own),np.corrcoef(fr,own)[0,1]))
json.dump(dict(glyph=W,space=round(gp,2),free=out,sides=side),open('/home/claude/gen2/work/widths.json','w'))
