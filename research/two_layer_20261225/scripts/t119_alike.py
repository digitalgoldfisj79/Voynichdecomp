import os,sys,json; BASE='/home/claude/fresh_20261223/'; os.environ['SECN']='stars'; exec(open(BASE+'scripts/t112_lib.py').read()); sys.path.insert(0,BASE+'scripts'); import t119_sections as Q
S,_=Q.lay(); PG={k:[[w for _,l in ls for w in l if WOK.fullmatch(w)] for _,ls in v] for k,v in S.items()}
CUT={'whole vords':lambda w:w,'first two glyphs':lambda w:''.join(gl(w)[:2]),'last two glyphs':lambda w:''.join(gl(w)[-2:])}; g=np.random.default_rng(119)
def js(a,b): return JS(cnt(a),cnt(b))
def test(X,Y,R=400):
    out={}; M=min(sum(map(len,X)),sum(map(len,Y)),900); draw=lambda P:(lambda z:z[g.choice(len(z),min(M,len(z)),False)])(np.array([w for p in P for w in p],dtype=object))
    al=X+Y; n=len(X)
    for c,f in CUT.items():
        f_=lambda a:[f(w) for w in a]; d=np.mean([js(f_(draw(X)),f_(draw(Y))) for _ in range(20)]); nul=[]
        for _ in range(R): i=g.permutation(len(al)); nul.append(js(f_(draw([al[j] for j in i[:n]])),f_(draw([al[j] for j in i[n:]]))))
        out[c]=(d,np.mean(nul),np.std(nul,ddof=1))
    return out,M
R=[]
for a,b in(('astro','zodiac'),('astro','rosettes'),('zodiac','rosettes'),('herbalA','herbalB')):
    o,M=test(PG[a],PG[b]); z={c:(d-m)/s for c,(d,m,s) in o.items()}; print(f'{a} / {b} ({M} vords each):',' | '.join(f'{c} {d:.3f} null {m:.3f} ({s:.3f}) {z[c]:+.1f} SD' for c,(d,m,s) in o.items()),'->','DIFFERENT' if sum(v>=2 for v in z.values())>=2 else 'not shown'); R.append((a,b,M,o))
o,M=test(PG['herbalA'][::2],PG['herbalA'][1::2]); print('herbal A, odd against even sides:',' | '.join(f'{c} {d:.3f} null {m:.3f} ({s:.3f}) {(d-m)/s:+.1f} SD' for c,(d,m,s) in o.items()))
