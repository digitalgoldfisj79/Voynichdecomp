"""T125: Naibbe texts in the manuscript's own lines, nine sections, same page order as t122.js. Writes /home/claude/sim/test/t125_books.json.
Greshko's naibbe_v2.py is used as downloaded (tables, decks, respacing, ambiguity rule). enc() below repeats his encrypt_naibbe with a hook for one more card; without the hook it must give his output sign for sign (checked)."""
import sys,json,re,random,collections,csv,glob,os,unicodedata,io
B='/home/claude/fresh_20261223/'; os.chdir(B+'work/t125'); sys.path.insert(0,B+'ext_naibbe/repo'); import naibbe_v2 as N
SEC=['herbalA','herbalB','astro','text','zodiac','baths','rosettes','pharma','stars']; OK=re.compile(r'[a-wyz]+'); GL=re.compile('ckh|cth|cph|cfh|ch|sh|.'); glyphs=GL.findall
D={s:json.load(open(B+f'work/t119_{s}.json')) for s in SEC}; ENTS=json.load(open(B+'work/t90n_herbalA/his_herbalA_0/cfg.json'))['entries']; HIS=[r for r in csv.reader(open('references/naibbe_tables.csv',encoding='utf-8-sig'))][1:]
CW0={k:dict(v) for k,v in N.CARD_WEIGHTS.items()}; A_CARDS={'alpha':8,'beta1':8,'beta2':8,'beta3':20,'gamma1':4,'gamma2':0}
def tables(rows):
    N.placeholder_to_glyph=dict(rows); N.unigram_glyphs={g for c,g in rows if c.startswith('unigram_')}; N.bigram_catalog=N.build_bigram_catalog(N.ALPHABET,N.TABLES,N.placeholder_to_glyph)
# --- refit, as T70/T90
def clean(t): return re.sub('[^a-z]','',N.clean_line(t))
txt=''.join(clean(e) for e in ENTS); cnt={s:collections.Counter() for s in ('unigram','prefix','suffix')}; r_=random.Random(1)
for _ in range(3):
    i=0
    while i<len(txt):
        if i==len(txt)-1 or r_.random()<17/36: cnt['unigram'][txt[i]]+=1; i+=1
        else: cnt['prefix'][txt[i]]+=1; cnt['suffix'][txt[i+1]]+=1; i+=2
PT={t:(CW0[False][t]/52+CW0[True][t]/78)/2 for t in CW0[False]}; HISG=dict((c,g) for c,g in HIS)
RK={s:sorted([c for c,_ in HIS if c.startswith(s+'_')],key=lambda c:(-cnt[s][c.split('_')[2]]*PT[c.split('_')[1]],c)) for s in cnt}
T1={'ch','sh','cfh','ckh','cph','cth','f','k','p','t','x'}; T2={'a','e','g','m','n'}
def cut(w):
    g=glyphs(w); i1=max([i for i,x in enumerate(g) if x in T1],default=-1)
    if 0<=i1<len(g)-1: return ''.join(g[:i1+1]),''.join(g[i1+1:])
    i2=min([i for i,x in enumerate(g) if x in T2],default=-1); return (''.join(g[:i2]),''.join(g[i2:])) if i2>0 else None
def fit(words):
    c=collections.Counter(words); top=[w for w,_ in sorted(c.items(),key=lambda x:(-x[1],x[0]))]; uni=top[:138]; pc,sc=collections.Counter(),collections.Counter()
    for w in top[138:]:
        x=cut(w)
        if x: pc[x[0]]+=c[w]; sc[x[1]]+=c[w]
    rows=[]; fill=[]; srt=lambda q:[p for p,_ in sorted(q.items(),key=lambda x:(-x[1],x[0]))]
    for state,mine in (('unigram',uni),('prefix',srt(pc)),('suffix',srt(sc))):
        mine=mine[:138]; n0=len(mine)
        for code in RK[state]:
            if len(mine)>=138: break
            if HISG[code] not in mine: mine.append(HISG[code])
        fill.append(138-n0); rows+=list(zip(RK[state],mine))
    return rows,fill
# --- our free rules, as a hook: True = one more card
HOUSE={'q':1,'t':1,'d':2,'o':2,'ch':3,'sh':3,'s':4,'y':4}; SHORT={'y':'a','l':'a','n':'a','r':'qdktpf','s':'qdktpf'}
def dislike(tok,pos,line,up,para,rr):
    g=glyphs(tok)[0]
    if pos>0: return g in SHORT.get(line[-1][-1],'')
    if para or not up: return False
    u=glyphs(up[0])[0]
    if g in HOUSE and HOUSE.get(g)==HOUSE.get(u) and rr.random()<.5: return True
    return g=='q' and u not in('d','o','ch','sh','s') and rr.random()<.5
class Deck:
    def __init__(s,u78): s.u=u78; s.d=N.create_card_deck(u78); s.i=0
    def draw(s):
        if s.i>=len(s.d): s.d=N.create_card_deck(s.u); s.i=0
        s.i+=1; return s.d[s.i-1]
def one(gr,deck):
    M=N.placeholder_to_glyph; T=N.naibbe_tables
    if len(gr)==1: return M[T[deck.draw()][('unigram',gr)]]
    for _ in range(N.MAX_BIGRAM_RETRIES):
        cp=T[deck.draw()][('prefix',gr[0])]; cs=T[deck.draw()][('suffix',gr[1])]; w=M[cp]+M[cs]
        if w in N.unigram_glyphs or any(p!=(cp,cs) for p in N.bigram_catalog.get(w,())): continue
        return w
    return w
def missing(rows):   # letters his tables lack stay as codes; must be none on this plaintext
    m=dict(rows); return [c for t in N.naibbe_tables.values() for c in t.values() if c not in m and c.split('_')[2] in set(txt)]
def write(pages,u78,seed,hook,st):
    random.seed(seed); rr=random.Random(seed+1); od=random.Random(seed*7+3); out=[]; stream=[]; 
    def grams():
        while True:
            for i in od.sample(range(len(ENTS)),len(ENTS)):
                c=clean(ENTS[i])
                if c: yield from ((g,j==0) for j,g in enumerate(N.respace_plaintext(c)))
    G=grams(); deck=None
    for f,g_,ls,*_ in pages:
        pg=[]
        for para,n in ls:
            line=[]; up=pg[-1] if pg else None
            for i in range(n):
                gr,new=next(G)
                if new or deck is None: deck=Deck(u78)      # his code shuffles a fresh deck for each text it is given
                w=one(gr,deck); st['n']+=1
                if hook:
                    if dislike(w,i,line,up,para,rr): w=one(gr,deck); st['again']+=1
                    if i==n-1 and n>2 and w[-1]=='r' and rr.random()<2/3: w=w[:-1]+'m'
                line.append(w)
            pg.append(line)
        out.append(pg)
    return out
if __name__=='__main__':
    tables(HIS); print('his cells',collections.Counter(c.split('_')[0] for c,_ in HIS),'letters without a cell',missing(HIS)[:5])
    # check of enc against his own function
    bad=0
    for k in range(20):
        t=clean(ENTS[k])[:3000]; random.seed(900+k); a=N.encrypt_naibbe(t,N.naibbe_tables,N.placeholder_to_glyph,use_78=k%2==1); random.seed(900+k); gs=N.respace_plaintext(t); dk=Deck(k%2==1); b=[one(g,dk) for g in gs]; bad+=a!=b
    print('my copy of his encryption differs from his in',bad,'of 20 texts')
    BK={}; files=sorted(glob.glob(B+'ext_naibbe/repo/figure_utils/gaskell_bowern_2022/data/naibbe/*.txt')); tx=[open(f,encoding='utf-8').read().split() for f in files]; BK['published']=[]
    for i in range(0,20,2):
        it=iter(tx[i]+tx[i+1]); BK['published'].append([[[next(it) for _ in range(n)] for _,n in ls] for s in SEC for h in D[s]['halves'] for f,g,ls,*_ in h['pages']])
    FIT={}
    for s in SEC:
        for h in (0,1): FIT[s,h]=fit([w for pg in D[s]['halves'][1-h]['pages'] for l in pg[3] for w in l.split() if OK.fullmatch(w)])
    print('cells he had to lend me (unigram, prefix, suffix, of 138 each):',{f'{s} {h}':v[1] for (s,h),v in FIT.items()})
    HA=[(c,'daiin' if re.fullmatch(r'unigram_\w+_n',c) else g) for c,g in HIS]; ST={}
    for arm in ('hisA','refit','hisA+','refit+'):
        BK[arm]=[]; st=ST[arm]=collections.Counter()
        for b in range(20):
            bk=[]
            for si,s in enumerate(SEC):
                for h in (0,1):
                    la=s in('herbalA','pharma')
                    if arm.startswith('refit'): tables(FIT[s,h][0]); u=b>=10
                    else: tables(HA if la else HIS); N.CARD_WEIGHTS[False]=A_CARDS if la else CW0[False]; u=False if la else True
                    bk+=write(D[s]['halves'][h]['pages'],u,125000+1000*b+10*si+h,arm.endswith('+'),st); N.CARD_WEIGHTS[False]=CW0[False]
            BK[arm].append(bk)
        print(arm,'more cards on',round(100*st['again']/st['n'],1),'vords in 100')
    json.dump(BK,open('/home/claude/sim/test/t125_books.json','w'))
