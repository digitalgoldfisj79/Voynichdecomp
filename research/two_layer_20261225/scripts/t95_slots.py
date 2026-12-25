"""T95: the slot list. Written from the two German herbals only, before any score.
RULE 1 a word is kept only if it answers one of ten questions a herbal answers about a plant or remedy: quality, part, making, carried in, how given, what it does, which ailment, which part of the body, who, look/time/amount/place/other plant.
RULE 2 the prose round the facts is dropped (good, make, says, calls, master, chapter, book, nature, describe, let, come, go, stand, find, use of 'thing', and so on).
RULE 3 FINE: words of the same root are one property. MEDIUM: words with the same meaning are one property. COARSE: the same answer for the reader is one property.
Line = question | coarse name | medium name = fine group / fine group ..."""
TXT='''quality|hot|hot=heisz hitze hitzig/warm erwärmen
quality|cold|cold=kalt kälte erkalten/kühlen kuhlen
quality|dry|dry=trocken trocknen/dorren dürr
quality|moist|moist=feucht feuchtung feuchtigkeit/naessen nätzen
quality|degree|degree=grad
part|root|root=wurzel wurz
part|herb|herb=kraut kräuter
part|leaf|leaf=blatt
part|flower|flower=blume
part|seed|seed=same/korn/kern
part|juice|juice=saft
part|fruit|fruit=frucht/apfel
part|bark|bark=rinde
part|resin|resin=gummi
part|stalk|stalk=stengel/stamm/ast/dorn
part|stalk|wood=holz/baum
making|boil|boil=sieden/kochen
making|pound|pound=stoszen/pulvern pulver
making|mix|mix=mischen vermischen/mengen vermengen/temperieren
making|burn|burn=brennen/asche/braten
making|squeeze|squeeze=drücken/seihen
making|gather|gather=sammeln/schneiden
making|boil|distil=destillieren
carrier|wine|wine=wein
carrier|water|water=wasser regenwasser
carrier|honey|honey=honig/met hoynichwasser
carrier|vinegar|vinegar=essich
carrier|oil|oil=öl baumöl dillöl
carrier|milk|milk=milch
carrier|honey|sugar=zucker tzucker/syropel sirup/latwerge
carrier|flour|flour=mehl/brot/gerste
carrier|salt|salt=salz/alaun
carrier|flour|egg=ei/henne
carrier|oil|fat=schmalz/wachs/butter
giving|drink|drink=trinken trank trunk getränk drunk
giving|eat|eat=essen/speise/kost
giving|take|take=nehmen einvornehmen/nutzen genutz nützen/brauchen gebrauchen/geben
giving|layon|lay on=legen
giving|layon|plaster=pflaster
giving|smear|smear=schmieren/salben salbe/streichen bestreichen
giving|wash|wash=waschen getzwagen/baden bad
giving|bind|bind=binden/hängen/tuch tüchlein
giving|smell|smell=rauch/geruch riechen
effect|removes|removes=benehmen/vertreiben treiben
effect|heals|heals=heilen/genesen/gesund gesundheit/helfen hilfe
effect|strengthens|strengthens=stärken stark/kraft kräftigen
effect|cleanses|cleanses=reinigen rein/laxieren
effect|opens|opens=öffnen/aufthun
effect|stops|stops=stopfen verstopfen verstopfung bestopfen/stillen
effect|softens|softens=erweichen weichen weich/sänftigen sanft
effect|draws|draws out=ziehen ausziehen
effect|draws|consumes=verzehren vertzehren
effect|brings|brings on=bringen beibringen
effect|harms|harms=schaden schädlich
effect|harms|kills=töten tödten
effect|digests|digests=verdauen
effect|brings|increases=mehren/gewinnen
ailment|pain|pain=weh wehen/schmerz/pein/stechen
ailment|wound|wound=wunde wunden
ailment|ulcer|ulcer=geschwür/apostem/blatter/beule/fistel/krebs
ailment|ulcer|swelling=geschwulst schwellen zerschwellen erswollen
ailment|poison|poison=vergift vergiftig vergiften/gift giftig
ailment|fever|fever=fieber
ailment|fever|plague=pestilenz
ailment|jaundice|jaundice=gelbsucht
ailment|dropsy|dropsy=wassersucht wassersüchtig
ailment|gout|gout=gicht gegicht/lahm
ailment|leprosy|leprosy=aussatz
ailment|leprosy|scab=grind/fleck/unrein/jucken
ailment|stone|stone=stein
ailment|worms|worms=wurm würmlein
ailment|cough|cough=husten/keichen/athem
ailment|flux|flux=flusz laufen
ailment|humour|phlegm=schleim
ailment|humour|melancholy=melancholie
ailment|humour|gall=galle
ailment|urine|urine=harn harnen/seichen seich
ailment|stool|stool=stuhlgang stuhl stoelgang
ailment|sweat|sweat=schwitzen schweisz
ailment|sleep|sleep=schlafen schlaf
ailment|birth|birth=geburt gebären
ailment|birth|womb=mutter/menstruum/fräulich
ailment|stool|vomit=speien
ailment|fever|thirst=durst
ailment|birth|lust=unkeuschheit
ailment|illness|illness=krankheit krank/sucht/siech/gebrest
ailment|poison|bite=beiszen
ailment|illness|death=tod sterben todt
ailment|illness|bad matter=böse/faul/materie
body|head|head=haupt
body|head|brain=hirn bregen gebregen
body|eye|eye=auge/gesicht
body|ear|ear=ohr
body|nose|nose=nase
body|mouth|mouth=mund/zunge
body|mouth|tooth=zahn
body|throat|throat=hals/kehle
body|head|face=antlitz/stirn
body|head|hair=haar
body|heart|heart=herz
body|breast|breast=brust
body|breast|lung=lunge
body|liver|liver=leber
body|spleen|spleen=milz
body|stomach|stomach=magen
body|belly|belly=bauch/darm gedärm/nabel
body|bladder|bladder=blase
body|bladder|kidney=niere
body|loins|loins=lende
body|loins|privates=gemächt/scham
body|limb|limb=glied gliegen/arm/bein/fusz/hand/finger
body|skin|skin=haut/fell
body|body|body=leib
body|blood|vein=ader
body|blood|blood=blut geblüt bluten geblut
body|skin|flesh=fleisch
who|woman|woman=frau
who|person|person=mensch/mann mannlich/leute
who|child|child=kind/jung
who|person|old=alt
who|beast|beast=tier/hund/wolf/schlange
look|white|white=weisz
look|black|black=schwarz
look|red|red=rot
look|yellow|yellow=gelb
look|green|green=grün/frisch
look|colour|colour=farbe/gestalt
look|big|big=grosz/lang/breit/hoch
look|small|small=klein/subtil/kurz
look|taste|sweet=süsz
look|taste|sharp=scharf
look|taste|bitter=bitter
look|big|thick=dick/grob
look|big|hard=hart
look|green|wild=wild
amount|weight|weight=loth/quintin quintlein/pfund/handvoll
time|day|day=tag
time|day|night=nacht/abend
time|day|morning=morgen/nüchtern
time|season|year=jahr
time|season|season=mai/sommer/winter
time|day|hour=stunde
place|place|land=land/berg/feld
place|place|earth=erde erdreich
place|place|sea=meer
place|place|sun=sonne
plant|plant|wormwood=wermut
plant|plant|rose=rose
plant|plant|southernwood=stabwurz
plant|plant|fennel=fenchel
plant|plant|rue=raute
plant|plant|mugwort=beifusz
plant|plant|myrrh=myrrhe
plant|plant|saffron=safran
plant|plant|lily=lilie
plant|plant|violet=viole
plant|plant|coriander=koriander
plant|plant|balsam=balsam
plant|plant|pepper=pfeffer
plant|plant|garlic=knoblauch/zwiebel lauch
plant|plant|fig=feige
plant|plant|almond=mandel
plant|plant|bean=bohne/linse
plant|plant|nut=nusz
plant|plant|cumin=kümmel
plant|plant|liquorice=süszholz
plant|plant|mustard=senf
plant|plant|nettle=nessel
plant|plant|plantain=wegerich'''
ROW=[(q,c,m,[g.split() for g in w.split('/')]) for q,c,r in (l.split('|') for l in TXT.split('\n')) for m,w in [r.split('=')]]
SINGLE={w:w for *_,gs in ROW for g in gs for w in g}; FINE={w:g[0] for *_,gs in ROW for g in gs for w in g}; MED={w:m for _,_,m,gs in ROW for g in gs for w in g}; COARSE={w:'·'+c for _,c,_,gs in ROW for g in gs for w in g}; QUEST={w:q for q,_,_,gs in ROW for g in gs for w in g}
assert sum(len(g) for *_,gs in ROW for g in gs)==len(SINGLE),'a word is on two lines'
def rnd(seed):
    """the same words in groups of the same sizes as MEDIUM, membership at random"""
    import random; w=sorted(SINGLE); random.Random(seed).shuffle(w); out={}; i=0
    for _,_,m,gs in ROW: n=sum(map(len,gs)); out.update({x:'?'+m for x in w[i:i+n]}); i+=n
    return out
MAPS={'single':SINGLE,'fine':FINE,'medium':MED,'coarse':COARSE,'random1':rnd(1),'random2':rnd(2)}
if __name__=='__main__':
    import pickle,collections,csv; B='/home/claude/fresh_20261223/'; X=pickle.load(open(B+'work/t92_counts.pkl','rb')); C=('noun','verb','adj'); P={}
    for n,M in MAPS.items():
        c=collections.Counter()
        for k in('GART 1487 full','Herbal 1511'):
            o=X[k]
            for l,p,_ in o:
                if p in C and l in M: c[M[l]]+=500/len(o)
        P[n]=c; T=sum(c.values()); v=[b for _,b in c.most_common()]; print(f"{n:8s} properties {len(c)} | commonest {c.most_common(1)[0][0]} {v[0]/T:.1%} | ten commonest {sum(v[:10])/T:.0%} | 52: {sum(v[:52])/T:.0%} 78: {sum(v[:78])/T:.0%} 104: {sum(v[:104])/T:.0%} | written per 100 words {T/10:.0f} |",' '.join(a for a,_ in c.most_common(14)))
    c=P['medium']; w=csv.writer(open(B+'T95_slot_list.csv','w')); w.writerow(['question','coarse','property','German words','per 1000 words','rank'])
    r={a:i+1 for i,(a,_) in enumerate(c.most_common())}
    for q,co,m,gs in sorted(ROW,key=lambda z:r.get(z[2],999)): w.writerow([q,co,m,', '.join(x for g in gs for x in g),round(c[m],2),r.get(m,'')])
