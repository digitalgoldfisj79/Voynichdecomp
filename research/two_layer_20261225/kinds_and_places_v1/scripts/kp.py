"""KINDS AND PLACES v1 (T144): the frozen second-generation system. One file: lists, writer, reader, step counts. No dice.
item = (kind, word, relation, number). A vord = [hook][sign][place]; sign = what kind of thing, place = where it stands on that kind's list."""
import json,re,random,collections,sys
sys.path.insert(0,'/home/claude/gen2/scripts'); sys.path.insert(0,'/home/claude/fresh_20261223/scripts')
C=collections.Counter; ORD=json.load(open('/home/claude/gen2/work/orders.json')); WD=json.load(open('/home/claude/gen2/work/widths.json')); GW=WD['glyph']; SP=WD['space']; GL=re.compile('c[ktpf]h|[cs]h|[a-z]')
wd=lambda t:sum(GW.get(g,1.) for g in GL.findall(t)); n=lambda t:len(GL.findall(t))
KIND=dict(thing='k',body='t',trouble='t',doing='ch',quality='sh',measure='d',time='d'); PAGES=dict(k=('k','kch'),t=('t','tch'),ch=('ch','chd'),sh=('sh','shd'),d=('d',)); TEN=('d','chd','shd')
SPELL=('name','thing','body','trouble'); NAMES=dict(k='thing',t='body or ailment',ch='doing',sh='quality',d='time or measure')
HOOK=dict(tall={'and':'qo','in':'o','of':'ol','for':'l','if':'y','not':'al','or':'or'},bench={'of':'ol','for':'l','if':'y','not':'al','or':'or'},d={'of':'ol','if':'y','not':'al','or':'or'})
shape=lambda g:'tall' if g[0] in 'kt' else 'bench' if g[:2] in('ch','sh') else 'd'
def places(card='all'): o=ORD[card]; return dict(tall=o['tall'][:18],bench=o['bench'][:18],d=o['d'][:10])
FIG=dict(zip('1234567890',ORD['all']['d'][:10]))
# spelling: fourteen first sounds, eighteen rhymes
CON='- s w b h k r m l g d f n st'.split(); RHY='en er es e et ol an el al ar at on as o or ot a os'.split(); SY=[a+b for a in('cho','sho') for b in('k','t','l','kch','tch','ckh','cth')]; CHEAR=dict(zip(CON,'(vowel) s/z w b/p h k/c r m l g/j d/t f/v n st/sch'.split()))
V_='aeiouäöüyâêîôûæœ'; ON={}
for k_,v_ in dict(k='gkcqXj',t='dt').items(): pass
def syllables(l):
    l=re.sub('[^a-zäöüßâêîôû]','',l.lower()).replace('ß','s').replace('sch','S').replace('ph','f').replace('qu','k').replace('ck','k').replace('tz','z').replace('ch','X').replace('th','t'); l=re.sub('^(ge|be|ver|er|ent|zer)(?=[^aeiouäöü]*[aeiouäöü].*[aeiouäöün]$)','',l) if len(l)>5 else l
    o=[(m[1],m[2],m[3]) for m in re.finditer(f'([^{V_}]*)([{V_}]+)([^{V_}]*?)(?=[^{V_}]?[{V_}]|$)',l)]; return o or [(l[:1],'e','')]
def con(o):
    o=o.replace('S','st').replace('X','h').replace('v','f').replace('j','g').replace('c','k').replace('q','k').replace('z','s').replace('p','b').replace('t','d') if not o.startswith(('S','st')) else 'st'
    return o if o=='st' else o[0] if o and o[0] in CON else '-'
def rhyme(v,c):
    r='a' if v[0] in 'aäâ' and v[:2] not in('ai','ay') else 'o' if v[0] in 'ouöüôû' else 'e'; x=c[:1]; return r+('r' if x=='r' else 'l' if x=='l' else 'n' if x and x in 'nm' else '' if not x else 's' if x in 'szSXf' else 't')
def spelled(word,P): return [SY[CON.index(con(a))]+P['bench'][RHY.index(rhyme(b,c))] for a,b,c in syllables(word)[:2]]
class Sheet:
    """one section's word lists, commonest first in the section's own source; the signs come from the card, the words from the book"""
    def __init__(s,items,card='all'):
        s.P=places(card); c=collections.defaultdict(C); s.pl={}; s.words={}
        for k,l,_,_ in items:
            if k in KIND: c[KIND[k]][l]+=1
        for m in c:
            sl=[(g,e) for g in PAGES[m] for e in s.P['d' if g in TEN else shape(g)]]; s.words[m]=[(w,)+x for (w,_),x in zip(c[m].most_common(len(sl)),sl)]
            for w,g,e in s.words[m]: s.pl[m,w]=(g,e)
        s.back={(g,e):(m,w) for (m,w),(g,e) in s.pl.items()}
OFF=frozenset()     # rules switched off for the emergence runs: again join head m hooks
def units(items,S,ct,off=OFF):
    """items -> (kind, first of a clause?, joined?, [vords])"""
    said={}; named={}; last=None; lastv=''
    for k,l,rel,num in items:
        if (k,l)==last and k!='number': ct['same thing twice running, left out']+=1; continue
        last=(k,l); ct['decisions']+=1                                               # what kind of thing is it?
        if rel: ct['decisions']+=1                                                   # which hook?
        hk=lambda sh: '' if 'hooks' in off or not rel else HOOK[sh].get(rel,'')
        if k=='number': ct['numbers']+=1; ct['items']+=1; t='sdy' if num==0 else ''.join('s'+FIG[x] for x in str(num)); lastv=t; yield 'number',rel,[t]; continue
        m=KIND.get(k); p=S.pl.get((m,l)) if m else None
        if p is None:
            if k not in SPELL: ct['dropped']+=1; continue
            ct['items']+=1; ct['exceptions']+=1; ct['decisions']+=1                   # said already?
            if l in named and 'again' not in off: ct['said again']+=1; lastv=named[l]; yield 'spelled',rel,[named[l]]; continue
            u=spelled(l,S.P); u[0]=hk('bench')+u[0]; ct['syllables']+=len(u); ct['spelled']+=1; named[l]=u[0]; lastv=u[-1]; yield 'spelled',rel,u; continue
        g,e=p; ct['items']+=1
        if e[0] in 'ao':
            ct['decisions']+=1                                                       # said already?
            if 'again' not in off and said.get(e)==p and rel!='not' and lastv!=e: ct['said again']+=1; lastv=e; yield 'again',rel,[e]; continue
        said[e]=p; ct['lookups']+=1; lastv=hk(shape(g))+g+e; yield k,rel,[lastv]
def vords(items,S,ct,off=OFF,cap=7):
    """writing together: what follows with no small word between is written on to the vord before while the two make seven glyphs or fewer"""
    v=None; vk=None
    for k,rel,us in units(items,S,ct,off):
        for j,t in enumerate(us):
            if v is not None and j==0 and rel=='' and k not in('spelled','again') and vk not in('spelled','again') and not(k==vk=='number') and v[-1]!='o' and 'join' not in off:
                ct['decisions']+=1
                if n(v+t)<=cap: v+=t; vk=k; ct['written together']+=1; continue
            if v is not None: yield v
            v=t; vk=k
    if v is not None: yield v
def head(v,first):
    """the head line: a vord that opens with k or t alone is written tall (p, f). The paragraph's first vord always carries a tall sign: its own k or t made tall,
    or else a p set before it (on a bench, cph, when a vowel follows)"""
    m=re.match('(qo|ol|or|al|o|l|y)?([kt])(?!h)',v)
    if m and (m[1] or not v[1:2]=='c') and (first or not m[1]): return v[:m.start(2)]+{'k':'p','t':'f'}[m[2]]+v[m.end(2):]
    if not first or re.match('[kt]ch',v): return v
    return ('cph' if v[0] in 'aoy' else 'p')+v
def unhead(v,first):
    if first and re.match('cph[aoy]',v): return v[3:]
    m=re.match('(qo|ol|or|al|o|l|y)?([pf])',v)
    if m and (m[1] or v[1] in 'aeoy') and not re.match('[pf]c',v): return v[:m.start(2)]+{'p':'k','f':'t'}[m[2]]+v[m.end(2):]
    return v[1:] if first and v[0]=='p' else v
def write_side(items,S,para,free,ct,off=OFF):
    """items: an iterator; 'said already' holds for the side. para: does ruled line y open a paragraph? free: its width"""
    out=[[] for _ in para]; y=0; x=0.; g=vords(items,S,ct,off); v=None
    while y<len(para):
        if v is None:
            v=next(g,None)
            if v is None: break
        o=out[y]; t=v
        if para[y]:
            if 'head' not in off:
                ct['decisions']+=1; t=head(v,not o); ct['exceptions']+=t!=v
        w=wd(t)+(SP if o else 0)
        if x+w<=free[y] or not o: o.append(t); x+=w; v=None; ct['vords']+=1; continue
        if 'm' not in off: ct['decisions']+=1
        if 'm' not in off and len(o)>2 and o[-1][-2:] in('ar','or'): o[-1]=o[-1][:-1]+'m'; ct['exceptions']+=1; ct['m']+=1
        y+=1; x=0.
    return out
# ---------------------------------------------------------------- the reader: only the text, the sheet and the rules
def split_units(v,P):
    """one vord -> [(hook, sign, place)]"""
    res=[]; E=dict(tall=set(P['tall']),bench=set(P['bench']),d=set(P['d']))
    m=re.match('(ol|or|al|l|y)?((?:cho|sho)(?:kch|tch|ckh|cth|k|t|l))(.+)$',v)
    if m and m[3] in E['bench'] and not(m[2][-1]=='l' and m[3] not in E['bench']): return [(m[1] or '','SPELL',m[2],m[3])]
    if v in E['tall']|E['bench']|E['d'] and v[0] in 'ao': return [('','AGAIN','',v)]
    i=0; first=True
    while i<len(v):
        m=re.compile('(qo|ol|or|al|o|l|y)?(kch|tch|chd|shd|k|t|ch|sh|d|s)(?=[aeoy]|dy)' if first else '()(kch|tch|chd|shd|k|t|ch|sh|d|s)(?=[aeoy]|dy)').match(v,i)
        if not m: return None
        g=m[2]; ok=E['d'] if g in TEN or g=='s' else E['tall' if g[0] in 'kt' else 'bench']; r=v[m.end():]; c=[e for e in ok if r.startswith(e)]; q=[]
        for e in c:
            rest=r[len(e):]
            if rest=='' or (e[-1]!='o' and re.match('kch|tch|chd|shd|k|t|ch|sh|d|s',rest)): q.append(e)
        if not q: return None
        e=max(q,key=len); res.append((m[1] or '','NUM' if g=='s' else 'LIST',g,e)); i=m.end()+len(e); first=False
    return res
def read_side(lines,para,S):
    """-> list of (kind of unit, hook, meaning) in order"""
    out=[]; said={}; inv={v:k for k,v in FIG.items()}; und={sh:{h:r for r,h in HOOK[sh].items()} for sh in HOOK}
    for y,l in enumerate(lines):
        for j,v in enumerate(l):
            if para[y]: v=unhead(v,j==0)
            if v[-1]=='m': v=v[:-1]+'r'
            u=split_units(v,S.P)
            if u is None: out.append(('?','',v)); continue
            num=''
            for h,t,g,e in u:
                if t!='NUM' and num: out.append(('number','','1/2' if num=='0' else num)); num=''
                if t=='NUM': num+=inv[e]
                elif t=='SPELL': out.append(('syllable',und['bench'].get(h,'') if h else '',CON[SY.index(g)]+'|'+RHY[S.P['bench'].index(e)]))
                elif t=='AGAIN': p=said.get(e); out.append(('again','',S.back[p][1]) if p else ('?','',v))
                else: said[e]=(g,e); out.append((S.back[g,e][0],und[shape(g)].get(h,'') if h else '',S.back[g,e][1]) if (g,e) in S.back else ('?','',v))
            if num: out.append(('number','','1/2' if num=='0' else num))
    return out
