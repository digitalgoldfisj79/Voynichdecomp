"""T144: the writing engine. A SYSTEM turns items into units (front sign, opener, ending, joined?); the RENDERER lays units on the page: joins, paragraph sign,
line break by width, line filler. No dice anywhere. Every step the scribe makes is counted."""
import json,re,collections,random,sys
sys.path.insert(0,'/home/claude/fresh_20261223/scripts'); sys.path.insert(0,'/home/claude/gen2/scripts'); import t136_fair as F, g10_source as Q
C=collections.Counter; WD=json.load(open('/home/claude/gen2/work/widths.json')); GL=re.compile('c[ktpf]h|[cs]h|[a-z]'); G=WD['glyph']; SP=WD['space']; FREE=WD['free']
KEY={'Herbal A':'herbalA','Herbal B':'herbalB','Astronomy':'astro','Text and marginalia':'text','Zodiac':'zodiac','Baths':'baths','Rosettes':'rosettes','Pharmaceutical':'pharma','Stars':'stars'}; SEC=[KEY[s['section']] for s in F.SIDES]
wd=lambda t:sum(G.get(g,1.) for g in GL.findall(t))
# the eighteen endings, commonest first (order taken from half 0, languages A and B weighed alike)
END='y ol aiin edy or ar ey eey ain al eol eedy o ody air eody eor eeol'.split()   # -am is kept back: at a line's end it says 'nothing, line full'
# ---------- syllables ----------
VOW='aeiouäöüyâêîôûæœ'
def syl(l):
    l=re.sub('[^a-zäöüßâêîôû]','',l.lower()).replace('ß','s').replace('sch','S').replace('ph','f').replace('qu','k').replace('ck','k').replace('tz','z').replace('ch','X').replace('th','t'); l=re.sub('^(ge|be|ver|er|ent|zer)(?=[^aeiouäöü]*[aeiouäöü].*[aeiouäöün]$)','',l) if len(l)>5 else l
    o=[]; 
    for m in re.finditer(f'([^{VOW}]*)([{VOW}]+)([^{VOW}]*?)(?=[^{VOW}]?[{VOW}]|$)',l): o.append((m[1],m[2],m[3]))
    return o or [(l[:1],'e','')]
ON={}
for k,v in dict(k='gkcqXj',t='dt',b='bp',f='f',w='wv',s='sz',S='S',h='h',l='l',r='r',m='m',n='n').items():
    for c in v: ON[c]=k
def onset(o):
    if not o: return '-'
    if o[:2] in('st','sp','sc','sk','sl','sm','sn','sw'): return 'S'
    return ON.get(o[0],'-')
def rhyme(v,c):
    row='a' if v[0] in 'aäâ' and v[:2] not in('ai','ay') else 'o' if v[0] in 'ouöüôû' else 'e'; x=c[:1]
    col='r' if x=='r' else 'l' if x=='l' else 'n' if x in('n','m') else '' if not x else 's' if x in('s','z','S','X','f') else 't'
    return row+col
RH=dict(e='y',en='ey',et='edy',er='eey',es='eedy',el='eol',a='o',an='aiin',ar='ar',al='al',at='ain',a_s='air',o='ody',on='or',ol='ol',ot='eody',os='eor')
RH['as']=RH.pop('a_s'); RH['or']='eeol'
# ---------- a system's lists ----------
class Lists:
    """each kind has its own list, commonest first; 18 places a page of the list, two pages at most. Made from the source book, never from the manuscript."""
    def __init__(s,streams,pages=2):
        c=collections.defaultdict(C)
        for st in streams:
            n=len(st) or 1
            for k,l,_,_ in st: c[k][l]+=1/n
        s.pl={}; s.words={}
        for k in c:
            if k in('name','number'): continue
            w=[l for l,_ in c[k].most_common(18*pages)]; s.words[k]=w
            for i,l in enumerate(w): s.pl[k,l]=(i//18,i%18)
class Count(C): pass
FRONT=dict(thing='k',body='t',doing='ch',quality='sh',number='d',measure='',time='s',trouble='l')
def opened(m,rel,o):
    """the opener that says how this item hangs on the one before"""
    if m in('k','t'): return {'':'','and':'qo','of':'o','if':'yo','not':'olo'}[rel]+m if o else m
    if m in('ch','sh'): return {'':'','and':'','of':'','if':'y','not':'ol'}[rel]+m if o else m
    return {'not':'ol'}.get(rel,'')+m if o else m
NAMEF={'k':'ckh','t':'cth','b':'cph','f':'cfh','s':'ockh','w':'octh','h':'ocph','m':'qockh','n':'qocth','l':'ycth','r':'yckh','S':'ocfh','-':'cth'}
ONF={'k':'k','t':'t','s':'ch','S':'sh','w':'ok','h':'qok','b':'d','m':'ot','n':'s','l':'qot','r':'kch','f':'tch','-':''}
def spell(l,n,ct,first=NAMEF):
    u=[]
    for i,(o,v,c) in enumerate(syl(l)[:n]): u.append(((first if i==0 else ONF)[onset(o)],RH[rhyme(v,c)],i>0)); ct['syllables']+=1
    return u
def kinds(items,L,ct,cfg):
    """K: front = kind of thing + how it hangs on the last; ending = its place on that kind's list. Said already in the paragraph: ending alone."""
    said={}
    for k,l,rel,num in items:
        if k=='P': said={}; yield 'P'; continue
        ct['items']+=1; ct['decisions']+=1+(rel!='')
        if k=='number': ct['lookups']+=0; yield [(opened('d',rel,cfg['op']),END[min(17,num)],cfg['join'])]; continue
        p=L.pl.get((k,l))
        if p is None:
            if k not in cfg['spell']: ct['dropped']+=1; continue
            ct['exceptions']+=1; ct['spelled']+=1; yield spell(l,cfg['nsyl'],ct); continue
        if cfg['again'] and said.get(p[1])==(k,l): ct['decisions']+=1; ct['again']+=1; yield [(opened('',rel,cfg['op']),END[p[1]],False)]; continue
        said[p[1]]=(k,l); ct['lookups']+=1; m=FRONT[k]
        if p[0]: m={'k':'kch','t':'tch','ch':'dch','sh':'dsh','s':'sch','l':'lch','':'d'}[m] if m!='s' else 'ych'
        yield [(opened(m,rel,cfg['op']) if p[0]==0 else ({'and':'qo','of':'o','if':'yo','not':'olo'}.get(rel,'') if m in('kch','tch') and cfg['op'] else {'not':'ol'}.get(rel,'') if cfg['op'] else '')+m,END[p[1]],cfg['join'] and k in('measure','quality') )]
def syllables(items,L,ct,cfg):
    """S: no list at all. Every word is written by its root: front = its first sound, ending = its rhyme."""
    for k,l,rel,num in items:
        if k=='P': yield 'P'; continue
        ct['items']+=1; ct['decisions']+=(rel!=''); u=spell(l,cfg['nsyl'] if k!='name' else 3,ct,ONF); f,e,_=u[0]; o={'':'','and':'y','of':'o','if':'d','not':'ol'}[rel] if cfg['op'] else ''; u[0]=((o+f) if not(o=='o' and f[:1] in 'oq') else f,e,False); yield u
def grid(items,L,ct,cfg):
    """G: one numbered list, A to Z; front = column, ending = row. The plainest codebook."""
    cols='ch qok sh d ok k ot t s qot cth kch tch'.split()+['']; w=sorted({l for k in L.words for l in L.words[k]}); w=w[:18*len(cols)]; ix={l:i for i,l in enumerate(w)}
    for k,l,rel,num in items:
        if k=='P': yield 'P'; continue
        ct['items']+=1
        if l not in ix and k not in cfg['spell']: ct['dropped']+=1; continue
        if l not in ix: ct['exceptions']+=1; ct['spelled']+=1; yield spell(l,cfg['nsyl'],ct); continue
        ct['lookups']+=1; i=ix[l]; yield [(cols[i//18],END[i%18],False)]
ORDER_=dict(doing=0,thing=1,name=1,measure=3,number=2,body=4,trouble=5,quality=6,time=7)
def ledger(items,L,ct,cfg):
    """L: like K, but each clause is set down in one fixed order: do, thing, how much, where, what ails, what kind, when"""
    def seq():
        buf=[]
        for x in items:
            if x[0]=='P' or x[2]=='if' or len(buf)>=7 or (x[0]=='doing' and sum(y[0]=='doing' for y in buf)>=2):
                yield from sorted(buf,key=lambda x:ORDER_[x[0]]); buf=[]
            if x[0]=='P': yield x
            else: buf.append(x)
    yield from kinds(seq(),L,ct,cfg)
def running(items,L,ct,cfg):
    """R: the front is written for the clause's main word and kept, only the ending changes, until a new thing or a new clause comes"""
    cur=None; now=[None]
    def tap():
        for x in items: now[0]=x; yield x
    for u in kinds(tap(),L,ct,cfg):
        x=now[0]
        if u=='P': cur=None; yield u; continue
        f,e,j=u[0]
        if len(u)==1 and x[0] in('thing','body'): cur=f; yield u; continue
        if len(u)==1 and cur and x[0] in('quality','trouble','measure','number') and x[2]!='not': ct['kept']+=1; yield [(cur,e,False)]; continue
        yield u
SYS=dict(K=kinds,S=syllables,G=grid,L=ledger,R=running)
CFG=dict(spell=('thing','name'),op=True,again=True,join=True,nsyl=2,para=True,fill=True,cap=8)
def write(system,streams,lists,seed=0,cfg={},pick=None,secmap=None):
    """-> pages of lines of vords for the manuscript's sides (free widths and paragraph starts only), and the step counts"""
    cfg=dict(CFG,**cfg); R=random.Random(seed); ct=Count(); at={}; pages=[]; log=[]
    for i,S in enumerate(F.SIDES):
        s=SEC[i]
        if pick is not None and i not in pick: pages.append([[] for _ in S['para']]); continue
        src=(secmap or {}).get(s,s); st=streams[src]
        if s not in at: at[s]=R.randrange(len(st))
        def feed():
            while True: yield st[at[s]%len(st)]; at[s]+=1
        lines=[]; fd=feed(); y=0; free=FREE[i]; para=S['para']; npar=[y for y,p in enumerate(para) if p]; units=None; carry=None
        def gen():
            for x in SYS[system](({0:0} and fd),lists[src],ct,cfg): yield x
        g=gen(); cur=[]; x=0.; first=True; y=0; out=[[] for _ in para]; pend=None
        def vords():
            """units -> vords: a joined unit is written on to the last vord while the whole stays short"""
            v=None
            for us in g:
                if us=='P': continue
                for f,e,j in us:
                    t=f+e
                    if v is not None and j and v[-1]!='o' and len(GL.findall(v+t))<=cfg['cap']: v+=t; ct['joined']+=1; continue
                    if v is not None: yield v
                    v=t
        vg=vords(); y=0
        while y<len(para):
            if pend is None: pend=next(vg)
            v=pend; start=para[y] and not out[y]
            if start and cfg['para']:
                ct['exceptions']+=1; m=re.match('(qo|o|y)?([kt])(?!h)',v); v=v[:m.start(2)]+{'k':'p','t':'f'}[m[2]]+v[m.end(2):] if m else 'p'+v
            w=wd(v)+(SP if out[y] else 0)
            if x+w<=free[y] or not out[y]: out[y].append(v); x+=w; pend=None; ct['vords']+=1; continue
            left=free[y]-x-SP; ct['decisions']+=1
            if cfg['fill'] and left>=wd('am'): out[y].append('dam' if left>=wd('dam') else 'am'); ct['vords']+=1; ct['fillers']+=1; ct['exceptions']+=1
            y+=1; x=0.
        pages.append(out)
    return pages,ct
def lists_for(streams,pages=2): return {s:Lists([v],pages) for s,v in streams.items()}
def streams():
    return {s:[x for b in bs for x in Q.stream(b)] for s,bs in Q.BOOKS.items()}
