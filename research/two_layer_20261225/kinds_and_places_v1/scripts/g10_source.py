"""T144: period sources -> a stream of items a note-taker would keep. item = (kind, lemma, relation, number)
kinds: thing body doing quality trouble time number measure name ; relation: '' and of if not (the strongest small word since the last item)"""
import pickle,re,collections
C=collections.Counter; T9=pickle.load(open('/home/claude/gen2/work/T9.pkl','rb'))
W=lambda s:set(s.split())
BODY=W('leib haupt auge mund magen brust leber ohr zahn nase herz bauch glied blase kehle zunge hirn haut lunge milz niere hals haar lende stirn schlaf ader hand fusz finger bein arm knie kind mensch frau mann weib leute mutter herr meister arzt gott sohn vater tochter meister mund rücken seite darm rippe nabel antlitz gesicht nerve gebärmutter schulter achsel mark fleisch blut geblüt menstruum engel kaiser könig fürst jungfrau römer jude vetter kindel bruder magd ritter pfarrer seele geist zahn nagel schwanz stimme leiche herz')
TROUBLE=W('siechtum sucht wunde geschwür geschwulst schmerz weh krankheit husten fieber hitze kälte flusz gicht gegicht schaden haupt-weh hauptweh wehtag siechtag(e) feuchtung feuchtigkeit feuchte durst wurm blatter fleck gebrest gebreste gebrech gift vergift pestilenz eiter schnupfen keichen verstopfung stein gelbsucht wassersucht fistel krebs tod schweisz grind beule brand ruhr krampf schwindel zorn sünde not noth widerwärtigkeit neigung')
TIME=W('tag nacht stunde zeit jahr monat morgen abend mai winter sommer herbst lenz woche mal minute vierteil sonntag montag dienstag mittwoche donnerstag freitag samstag januar februar märz april juni juli august september oktober november dezember hornung weinmonat vollmond neumond mittag mitternacht anfang ende alter ostern fasten')
MEASURE=W('loth pfund quintlein quintin unze theil handvoll löffel masz masze grad seidel quart becher gran teil')
NUM={'ein':1,'eins':1,'zwei':2,'drei':3,'vier':4,'fünf':5,'sechs':6,'sieben':7,'acht':8,'neun':9,'zehn':10,'elf':11,'zwölf':12,'halb':0,'zwanzig':20,'dreiszig':30,'vierzig':40,'fünfzig':50,'sechzig':60,'hundert':100}
REL={}
for r,ws in {'and':'und mit auch damit samt','in':'in an zu auf bei unter über um darauf darin darunter hinter neben zwischen gen oben','of':'von aus ab davon daraus','for':'für wider wi(e)der gegen dasz darum durch vor','if':'wann wenn ob so dann denn danach darnach swenn swer als bis nach','not':'nicht kein ohne icht nie niemand nimmer','or':'oder noch aber'}.items():
    for w in ws.split(): REL[w]=r
RANK={'':0,'and':1,'in':2,'of':3,'for':4,'or':5,'if':6,'not':7}
SKIP=W('sprechen capitel buch heiszen nennen schreiben sagen beschreiben')   # talk about the book itself; kept out of notes only where asked (notes=True)
pos=collections.defaultdict(C)
for b,v in T9.items():
    if not b.startswith(('bath','water','women')):
        for l,p,_ in v: pos[l][p]+=1
def kind(l,p):
    if l in NUM and p in('number','adj'): return 'number'
    if l in BODY: return 'body'
    if l in TROUBLE: return 'trouble'
    if l in TIME: return 'time'
    if l in MEASURE: return 'measure'
    return {'noun':'thing','verb':'doing','adj':'quality','name':'name','latin':'name','?':'name','number':'number'}.get(p)
def items(tokens,junk=False):
    """tokens (lemma,pos,raw) -> items"""
    out=[]; rel=''
    for l,p,r in tokens:
        if p=='function' or l in REL and p not in('noun','verb','adj'):
            q=REL.get(l,''); rel=q if RANK[q]>RANK[rel] else rel; continue
        if p=='?' and junk: continue       # words the dictionary did not know: scanning errors and odd spellings, dropped in the long books
        if p in('latin','?','name') and len(l.strip('~'))<4: continue
        l=l.strip('~').lower(); k=kind(l,p)
        if not k: continue
        if k=='number' and l not in NUM: k='name'
        out.append((k,l,rel,NUM.get(l) if k=='number' else None)); rel=''
    return out
BOOKS=dict(herbalA=['GART 1487 full'],herbalB=['GART 1487 full'],pharma=['Breslau','Ortolf'],stars=['Health 1443','Mainau c1400','Practica 1496'],baths=['baths and women'],rosettes=['Mainau c1400','Nature c1350'],zodiac=['Health 1443'],astro=['Mainau c1400','Practica 1496'],text=['Health 1443','Mainau c1400'])
_c={}
def windows(words,books,r=40):
    o=[]
    for b in books:
        v=T9[b]; keep=set()
        for i,x in enumerate(v):
            if x[0] in words: keep.update(range(max(0,i-r),min(len(v),i+r)))
        o+=[v[i] for i in sorted(keep)]
    return o
T9['baths and women']=windows(W('bad baden badestube bähen schwitzen'),['Health 1443','Breslau','Ortolf','Admont','Pfalzpaint'])+windows(W('frau weib mutter menstruum gebären gebärmutter schwanger empfangen'),['Breslau','Ortolf','Admont'],25)
def stream(book):
    if book not in _c:
        v=T9[book]
        if book.startswith(('bath','women','water')): v=[(l,(pos[l].most_common(1)[0][0] if l in pos else 'noun'),r) for l,p,r in v]
        _c[book]=items(v,junk=True)
    return _c[book]
if __name__=='__main__':
    for b in T9:
        if b.startswith('water'): continue
        s=stream(b); n=len(s); k=C(x[0] for x in s); r=C(x[2] for x in s); print(f'{b:20s}{n:6d}',{a:round(100*v/n) for a,v in k.most_common()},{a or '-':round(100*v/n) for a,v in r.most_common()})
