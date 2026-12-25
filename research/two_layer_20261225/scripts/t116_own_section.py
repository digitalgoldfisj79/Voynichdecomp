"""T116 Q4: the build's writing for each section against the real writing-half of every section. Three cuts, none of them our split. One process a build section: python3 t116_own_section.py write SEC ; then: score"""
import sys,os,json,random as _r; BASE='/home/claude/fresh_20261223/'
if sys.argv[1]=='write':
    sec=sys.argv[2]; os.environ['SECN']=sec; NEWLISTS=True; PF_ROW='other'; exec(open(BASE+'scripts/t116_lib.py').read()); X=[]
    ia=[C.names.index(f) for f,_ in HL[0]]
    for seed in range(5): W,_=build(o,7000+seed); X.append([w for i in ia for l in W[i] for w in l if WOK.fullmatch(w)])
    json.dump(dict(build=X,real=[w for i in ia for l in C.PG[i] for w in l if WOK.fullmatch(w)],other=[w for f,_ in HL[1] for l in C.PG[C.names.index(f)] for w in l if WOK.fullmatch(w)]),open(BASE+f'work/t116_q4_{sec}.json','w'))
else:
    os.environ['SECN']='stars'; exec(open(BASE+'scripts/t112_lib.py').read()); S=['herbalA','pharma','herbalB','stars','bathing','sky']; D={s:json.load(open(BASE+f'work/t116_q4_{s}.json')) for s in S}
    CUT={'whole vords':lambda w:w,'first two glyphs':lambda w:''.join(gl(w)[:2]),'last two glyphs':lambda w:''.join(gl(w)[-2:])}; rows=[]
    M=min(min(len(D[s][k] if k!='build' else D[s]['build'][0]) for k in('build','real','other')) for s in S); print('vords drawn a text',M)
    g=np.random.default_rng(116)
    def dist(x,y,f,R=6):
        d=[]
        for _ in range(R): a=[f(x[i]) for i in g.choice(len(x),M,False)]; b=[f(y[i]) for i in g.choice(len(y),M,False)]; d.append(jsx(a,b))
        return float(np.mean(d))
    for c,f in CUT.items():
        for who in('build','real other half'):
            ok=0
            for a in S:
                v={b:(np.mean([dist(D[a]['build'][k],D[b]['real'],f,2) for k in range(3)]) if who=='build' else dist(D[a]['other'],D[b]['real'],f)) for b in S}; n=min(v,key=v.get); ok+=n==a; rows.append([c,who,a]+[round(v[b],4) for b in S]+[n])
                print(f'{c:18s}{who:17s}{a:9s}',' '.join(f'{v[b]:.3f}' for b in S),'nearest',n)
            print('   own section nearest',ok,'of 6',flush=True)
    import csv; csv.writer(open(BASE+'T116_own_section.csv','w')).writerows([['cut','writing by','of section']+['to real '+s for s in S]+['nearest']]+rows)
