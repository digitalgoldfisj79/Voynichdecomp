"""T130: one period German passage a section, written by the printed rules with the printed tables (half 0), on the layout of a real half-0 folio: the first paragraph with room for every note. Throws from random.Random(seed), first seed that uses every note; every throw kept by its place so build11 can be fed the same dice."""
import json,pickle,random,sys,collections
B='/home/claude/fresh_20261223/'; sys.path.insert(0,B+'scripts'); import t130_scribe as S
G=pickle.load(open(B+'work/t116_counts.pkl','rb'))
P={'herbalA':('GART 1487 full',28628,38,'Gart der Gesundheit, Mainz 1487, ch. 69','f1v'),
   'herbalB':('GART 1487 full',29474,37,'Gart der Gesundheit, Mainz 1487, ch. 72','f26r'),
   'astro':('Mainau c1400',1342,39,'Mainau book of nature, end of the 14th c.','f68v1'),
   'text':('Health 1443',7560,55,'Health book, 1443 (Swabian): the planets','f1r'),
   'zodiac':('Health 1443',14422,57,'Health book, 1443 (Swabian): the signs','f71r'),
   'baths':('Health 1443',17318,29,'Health book, 1443 (Swabian): bathing','f75r'),
   'rosettes':('Mainau c1400',110,62,'Mainau book of nature, end of the 14th c.: the world','f85r1'),
   'pharma':('Ortolf',23387,38,'Ortolf von Baierland, Arzneibuch','f88r'),
   'stars':('Health 1443',6919,39,'Health book, 1443 (Swabian): Mercury','f103r')}
EN={s:pr['en'] for s,v in json.load(open('/home/claude/sim/build9/data0.json'))['sec'].items() for pr in v['pre'] if pr['folio']==P[s][4]}
CONTENT=('noun','verb','adj')
def run(T,ls,notes,seed):
    rng=random.Random(seed); th={}; used=[]
    def throw(k):
        if k not in th: th[k]=(rng.randint(1,6),rng.randint(1,6))
        used.append(k); return th[k]
    def close(k):
        kk=('close',)+tuple(k)
        if kk not in th: th[kk]=(rng.randint(1,6),0)
        used.append(kk); return th[kk][0]<=4
    log=[]; out,nx=S.page(T,ls,notes,throw,close,log); return out,nx,log,th,used
OUT={}
for s,(bk,i,n,src,fol) in P.items():
    T=json.load(open(B+f'work/t130_print_{s}.json')); q=G[bk][i:i+n]
    pages=[p for p in T['pages']]; order=sorted(pages,key=lambda p:p[0]!=fol)
    done=None
    for f,g,ls,real in order:
        W=T['words'][g]; words=[l for l,p,_ in q if p in CONTENT and l in W]; notes=[T['strip'][W.index(l)] for l in words]
        paras=[]
        for k,(p,m) in enumerate(ls):
            if p or not paras: paras.append([])
            paras[-1].append((k,(bool(p),m)))
        for par in paras:
            lay=[x for _,x in par]
            if sum(m for _,m in lay)<2*len(notes): continue
            for seed in range(1,40):
                out,nx,log,th,used=run(T,lay,notes,seed)
                if nx==len(notes): done=(f,g,par,lay,real,seed,out,log,th,used,words,notes); break
            if done: break
        if done: break
    f,g,par,lay,real,seed,out,log,th,used,words,notes=done
    lastline=max(x['line'] for x in log if x['note'])
    out=out[:lastline+1]; lay=lay[:lastline+1]; log=[x for x in log if x['line']<=lastline]; reallines=[real[k] for k,_ in par][:lastline+1]
    back=S.readback(T,out); assert back==notes,(s,back,notes)
    lost=[(l,x) for l,p,x in q if p in CONTENT+('name','?') and not (p in CONTENT and l in T['words'][g])]
    OUT[s]=dict(book=bk,src=src,raw=[x for _,_,x in q],lemma=[(l,p) for l,p,_ in q],words=words,notes=notes,lost=lost,folio=f,group=g,first_line=par[0][0],layout=lay,real=reallines,out=out,seed=seed,
               log=[{**x,'fired':dict(x['fired'])} for x in log],throws=[[list(k),list(th[k])] for k in dict.fromkeys(used)],en=EN.get(s,''))
    print(f"{s:9s} {bk:15s} folio {f:6s} group {g} lines {par[0][0]+1}-{par[0][0]+lastline+1} seed {seed} notes {len(notes)} vords {sum(map(len,out))} closed {sum(x['closed'] for x in log)} reads back {back==notes}")
json.dump(OUT,open(B+'work/t130_passages.json','w'),ensure_ascii=False)
