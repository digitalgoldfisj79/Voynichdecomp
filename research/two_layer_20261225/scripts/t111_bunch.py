"""T111 A: do common items lie evenly over the folio sides while rare ones bunch? German known answers at each section's own layout"""
import io,contextlib,os
os.environ['SECN']='herbalB'; BASE_='/home/claude/fresh_20261223/'
with contextlib.redirect_stdout(io.StringIO()): exec(open(BASE_+'scripts/t90_a74.py').read().split("os.makedirs(BASE + 'work/t74_txt'")[0])
SEC5={'herbal A':('H','A','P'),'pharma':('P','A','P'),'herbal B':('H','B','P'),'stars':('S','B','P'),'quire 13':('B','B','P')}
PAGES={s:[(f,[w for _,l in ls for w in l if re.fullmatch('[a-wyz]+',w)]) for f,ls in _lay(d)] for s,d in SEC5.items()}; PAGES={s:[(f,v) for f,v in P if len(v)>=20] for s,P in PAGES.items()}; _sp,_gl=split,glyphs
exec(open(BASE_+'scripts/t110_cuts.py').read().split("\nif __name__")[0]); split=_sp; glyphs=_gl; BASE_='/home/claude/fresh_20261223/'
LAYS={s:[len(v) for _,v in P] for s,P in PAGES.items()}
def bunch(pg,lo=10,hi=78):
    """pg = list of lists of items. -> extra variance of the top band and of the rest"""
    n=np.array([len(p) for p in pg],float); C=[collections.Counter(p) for p in pg]; T=collections.Counter(); [T.update(c) for c in C]; N_=n.sum(); r=[k for k,_ in T.most_common(hi)]; out=[]
    for band in(r[:lo],r[lo:hi]):
        a=b=0
        for k in band:
            o=np.array([c[k] for c in C],float); p=T[k]/N_; e=n*p; a+=((o-e)**2-e*(1-p)*(1-n/N_)).sum(); b+=(e**2).sum()
        out.append(a/b)
    return out
def ratio(x): return max(x[0],0)/x[1] if x[1]>0 else float('nan')
def pages(v,lay):
    if len(v)<sum(lay): return None
    i=0;o=[]
    for n in lay: o.append(v[i:i+n]); i+=n
    return o
FILL=np.array([18,11,9,9,4,4,4,3],float); FILL/=FILL.sum(); gr=np.random.default_rng(111)
def pad_in(v,q=.55):
    o=[]
    for x in v:
        while gr.random()<q: o.append(f'~{gr.choice(8,p=FILL)}')
        o.append(x)
    return o
def kinds(T):
    W=[(t[0] or re.sub('[^a-z]','',t[2].lower())) for t in T if re.search(r'\w',t[2]) and not t[1].startswith('$')]; c=[t[0] for t in T if con(t[1]) and t[0]]; sp=stream(T,'every word')
    return {'every word':W,'content words':c,'content, padded':pad_in(c),'word endings':[EN['from last vowel'](x) for x in sp]}
if __name__=='__main__':
    print({s:(len(l),sum(l)) for s,l in LAYS.items()}); BK=[k for k in OK if len(S[k])>2500]; D={}
    SRC={k:S[k] for k in BK}; 
    for k in('GART 1487 full','Breslau','Ortolf','Admont'): SRC[k]=[(l,{'noun':'NA','verb':'VVFIN','adj':'ADJA'}.get(p,'KON'),a) for l,p,a in Y[k]]
    for k,T in SRC.items():
        for u,v in kinds(T).items():
            for s,l in LAYS.items():
                p=pages(v,l)
                if p: D[u,s,k]=bunch(p)
    r=random.Random(1110); b=sorted(SRC); r.shuffle(b); DEV=set(b[::2]); pickle.dump((D,DEV),open(BASE_+'work/t111_german.pkl','wb')); LINE={}
    for s in LAYS:
        g={u:([ratio(x) for (a,t,k),x in D.items() if a==u and t==s and k in DEV],[ratio(x) for (a,t,k),x in D.items() if a==u and t==s and k not in DEV]) for u in('every word','content words','content, padded','word endings')}
        m=lambda x:float(np.median(x)) if x else float('nan'); lo=max(m(g['every word'][0]),m(g['content, padded'][0])); L=(lo+m(g['content words'][0]))/2; h=lambda u,f:np.mean([f(x) for x in g[u][1]]) if g[u][1] else float('nan')
        ok=[h('every word',lambda x:x<L),h('content, padded',lambda x:x<L),h('content words',lambda x:x>=L)]; LINE[s]=(L,all(o>=.8 for o in ok)); print(f"{s:9s} medians dev",{u:round(m(v[0]),2) for u,v in g.items()},f"line {L:.2f} | held out right: every word {ok[0]:.0%} padded {ok[1]:.0%} content {ok[2]:.0%} | word endings under the line {h('word endings',lambda x:x<L):.0%} | n held {[len(v[1]) for v in g.values()]} {'JUDGED' if LINE[s][1] else 'not judged'}")
    pickle.dump(LINE,open(BASE_+'work/t111_line.pkl','wb'))
