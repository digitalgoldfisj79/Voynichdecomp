"""T108 endings: distance of each text from its own section; gaps between the five groups; the same with a plain cut in place of our endings"""
import sys,glob,re,collections,pickle,io,contextlib,os,csv,itertools,numpy as np
os.environ['SECN']='herbalB'; BASE='/home/claude/fresh_20261223/'
with contextlib.redirect_stdout(io.StringIO()): exec(open(BASE+'scripts/t90_a74.py').read().split("os.makedirs(BASE + 'work/t74_txt'")[0])
LAY={'herbalB':_lay(('H','B','P')),'stars':_lay(('S','B','P')),'bathing':_lay(('B','B','P'))}
_g={75:2,84:2,78:2,81:2,76:3,83:3,77:3,82:3,79:4,80:4}
GRP=lambda f,s:0 if s=='herbalB' else 1 if s=='stars' else _g[int(re.match(r'f(\d+)',f).group(1))]
CUT={'our endings':lambda w:split(w)[1],'last glyph':lambda w:glyphs(w)[-1],'last two':lambda w:''.join(glyphs(w)[-2:]),'last three':lambda w:''.join(glyphs(w)[-3:])}
def js(a,b):
    n,m=sum(a.values()),sum(b.values()); d=0
    for k in set(a)|set(b): p,q=a[k]/n,b[k]/m; r=(p+q)/2; d+=(p*np.log2(p/r) if p else 0)/2+(q*np.log2(q/r) if q else 0)/2
    return d
def groups(path,s):
    """words of a written text, back to the folio sides by line count"""
    T=[l.split() for l in open(path).read().split('\n')]; out=collections.defaultdict(list); i=0
    for f,ls in LAY[s]:
        for _ in ls: out[GRP(f,s)]+=T[i]; i+=1
    assert i in(len(T),len(T)-1),(i,len(T)); return out
rng_=np.random.default_rng(108)
def dist(a,b,fn,n=1400,R=25):
    x,y=[fn(w) or '-' for w in a],[fn(w) or '-' for w in b]; n=min(n,len(x),len(y)); z=x+y; d=[];f=[]
    for _ in range(R): d.append(js(collections.Counter(rng_.choice(x,n,False)),collections.Counter(rng_.choice(y,n,False)))); q=rng_.choice(z,2*n,False); f.append(js(collections.Counter(q[:n]),collections.Counter(q[n:])))
    return np.mean(d)-np.mean(f)
S=['herbalB','stars','bathing']; MS={s:groups(BASE+f'work/t108_txt/manuscript{s} - 00.txt',s) for s in S}; MG={g:w for s in S for g,w in MS[s].items()}; print('vords a group',{g:len(w) for g,w in sorted(MG.items())})
PR=list(itertools.combinations(range(5),2)); NM=['herbal B','stars','pools','tubes','79/80']
FILES=lambda a,s: sorted(glob.glob(BASE+('work/t108_wrong/' if '_' in a else 'work/t108_txt/')+f'{s}@{a} - *.txt')); ARMS=['own','order','shared','fitted','fitfronts']+sorted({re.search('@(.*?) - ',p).group(1) for p in glob.glob(BASE+'work/t108_wrong/*')})
if __name__=='__main__':
    rows=[['cut','version','herbal B','stars','bathing','mean','SD of mean','gaps between groups: miss','SD','nearest section is its own']]; OUT={}
    for cn,fn in CUT.items():
        MC={s:collections.Counter(fn(w) or '-' for ws in MS[s].values() for w in ws) for s in S}; mg=np.mean([[dist(MG[a],MG[b],fn) for a,b in PR] for _ in range(4)],0); print('\n##',cn,'| manuscript gaps',{NM[a]+'/'+NM[b]:round(v,3) for (a,b),v in zip(PR,mg)}); print('  sections apart, raw',{a+'/'+b:round(js(MC[a],MC[b]),3) for a,b in itertools.combinations(S,2)})
        for arm in ARMS:
            F={s:FILES(arm,s) for s in S}; D=[]; G=[]; near=[]
            for i in range(10):
                T={s:groups(F[s][i],s) for s in S}; C={s:collections.Counter(fn(w) or '-' for ws in T[s].values() for w in ws) for s in S}; D.append([js(C[s],MC[s]) for s in S]); near+=[min(S,key=lambda z:js(C[s],MC[z]))==s for s in S]; g={k:v for s in S for k,v in T[s].items()}; G.append([dist(g[a],g[b],fn,R=8) for a,b in PR])
            D,G=np.array(D),np.array(G); m=np.sqrt(((G-mg)**2).mean(1)); OUT[cn,arm]=(D,G,m); print(f"{arm:14s} from own section {D.mean(0).round(3)} SD {D.std(0,ddof=1).round(4)} mean {D.mean():.3f} | gaps {G.mean(0).round(3)} miss {m.mean():.4f} ({m.std(ddof=1):.4f}) near {np.mean(near):.0%}"); rows.append([cn,arm,*D.mean(0).round(4),round(D.mean(),4),round(D.mean(1).std(ddof=1),4),round(m.mean(),4),round(m.std(ddof=1),4),round(np.mean(near),2)])
    csv.writer(open(BASE+'T108_endings_table.csv','w')).writerows(rows); pickle.dump((OUT,ARMS),open(BASE+'work/t108_shape.pkl','wb'))
