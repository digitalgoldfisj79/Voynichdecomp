"""T118: one data file for the page. Nothing typed by hand but names, English and glosses."""
import json,re,collections,pickle,sys,os
B='/home/claude/fresh_20261223/'; SEC=['herbalB','herbalA','pharma','stars','bathing','sky']; X={s:json.load(open(f'sec_{s}.json')) for s in SEC}; D=json.load(open(B+'work/t116_demo.json')); G=pickle.load(open(B+'work/t116_counts.pkl','rb'))
src=open(B+'scripts/t116_make_sheet.py').read(); GL=dict(x.split('=') for x in re.search(r"GL=dict\(x\.split\('='\) for x in '''(.*?)'''",src,re.S)[1].split('|')); NOUN=set(re.search(r"NOUN=set\('(.*?)'\.split",src,re.S)[1].split()); ns={}; exec(src[src.index('EN={'):src.index("CSS='''")],ns)
def ger(w): w=w.replace('sz','ß'); return w[0].upper()+w[1:] if w in NOUN or w.replace('ß','sz') in NOUN else w
ch=lambda i:chr(48+i)
def tab(h): return dict(strip=h['strip'],fill=h['fillers'],bare=h['bare'],ft={k:' '.join(v) for k,v in h['ft'].items()},fr={k:' '.join(x or '-' for x in v) for k,v in h['fronts'].items()})
streams=[]; out={}
for s in SEC:
    x=X[s]; W=x['words']['0']; gs=x['groups']; bk={}
    for g in gs:
        ids=[]
        for q in x['seq'][g]:
            t=''.join(map(ch,q)); 
            if t not in streams: streams.append(t)
            ids.append(streams.index(t))
        bk[g]=ids
    d=D[s]; k=0; tok=[]
    for r,(l,p) in zip(d['raw'],d['lemma']):
        n=-1
        if k<len(d['words']) and l==d['words'][k]: n=W.index(l); k+=1
        tok.append([r.lower().replace('mercurius','mercurius'),n])
    assert k==len(d['words']); rl=next(ls for f,p_,ls in ((f,0,l) for f,l in json.load(open(B+f'work/t116_print_{s}.json'))['written']) if f==d['folio'])
    # the layout is the first paragraph with room, as on the sheet
    lay=None; i=0
    for a in range(len(rl)):
        if rl[a][0] and [l for _,l in rl[a:a+len(d['real'])]]==d['real']: j=a+1; 
        else: continue
        while j<len(rl) and not rl[j][0]: j+=1
        lay=[len(l) for _,l in rl[a:j]]; break
    if lay is None: lay=[len(l) for l in d['real']]
    out[s]=dict(n=x['halves'][0]['cells'],words=[ger(w) for w in W],gloss=[GL[w] for w in W],book=bk,t=[tab(h) for h in x['halves']],pages=[[[0,p[1],' '.join(('P' if a else '')+str(n) for a,n in p[2])] [1:] for p in h['pages']] for h in x['halves']],pre=[dict(name=ns['SRC'][s],tok=tok,en=ns['EN'][s],folio=d['folio'],lay=lay,real=[' '.join(l) for l in d['real']])])
# the film's page
f=json.load(open('/home/claude/film/work/text.json')); p=f['pages']['f26v']; W=X['herbalB']['words']['0']; last=max(e.get('pos',0) for e in p['log'] if e.get('note')); end=[i for i,r in enumerate(f['source']) if r=='magen'][0]; raw=f['source']; 
if raw[0]=='uro': raw=raw[1:]; lem=f['lemma'][1:]; sh=1
else: lem=f['lemma']; sh=0
tok=[[r,W.index(l) if l in W and q in('noun','verb','adj') else -1] for r,(l,q) in zip(raw,lem)][:end]
notes=[W[n] for _,n in tok if n>=0]; used=[e['word'] for e in p['log'] if e.get('note')]; print('film notes',len(used),'match',notes[:len(used)]==used,'last',last,'|',' '.join(r for r,_ in tok))
first=[e for e in p['log'] if e['line']==0]; rec=dict(own=p['own'],ownf=p['ownf'],v=[[e['a'],e['b'],e['A'],e['B'],int(e['closed'])] for e in first],w=[e['w'] for e in first],line=p['lines'][0])
EN='Origanum is called wild marjoram. It is hot and dry in the third degree. Boiled with wine and drunk, it is good against the bites of all beasts. Taken with honey water it is good against poison. Drunk, it brings on women’s courses. Powdered and eaten with honey it drives out a cough. Boiled, and the water taken, it drives out shortness of breath. The juice held in a sore mouth heals it. The juice with a woman’s milk, poured in the ear, drives out the soreness there. Whoever cannot digest well should eat marjoram and drink clear wine, and he will digest well. Taken with warm wine it drives out griping in the belly and the stomach.'
out['herbalB']['pre'].insert(0,dict(name='Breslau medicine book, about 1300',tok=tok,en=EN,folio='f26v',lay=[len(l) for l in p['real']],real=[' '.join(l) for l in p['real']],film=rec))
# every period spelling that belongs to a word on one of the lists
U=sorted({w for s in SEC for w in X[s]['words']['0']}); C=collections.defaultdict(collections.Counter)
nz=lambda r:re.sub('[^a-zäöüß]','',r.lower())
for b,q in G.items():
    for l,p_,r in q: 
        r=nz(r)
        if len(r)>1: C[r][(l,p_ in('noun','verb','adj'))]+=1
F=collections.defaultdict(list); n=0
for r,c in C.items():
    (l,ok),k=c.most_common(1)[0]
    if ok and l in U and k>=.5*sum(c.values()) and sum(c.values())>=2: F[l].append(r); n+=1
for l in U:
    for v in {l,l.replace('sz','ß'),l.replace('sz','ss')}: 
        if v not in F[l]: F[l].append(v)
print('spellings',n,'for',len(U),'words; streams',[len(s) for s in streams]); fm={ger(l):' '.join(sorted(F[l])) for l in U}
json.dump(dict(sec=out,streams=streams,forms=fm),open('data0.json','w'),ensure_ascii=False,separators=(',',':')); print(os.path.getsize('data0.json')//1024,'KB'); print({s:(out[s]['pre'][-1]['lay'],out[s]['pre'][-1]['folio']) for s in SEC})
