"""T103: which hand-tagged German texts speak of stars, baths or women's medicine? share of telling words per 1,000, every text in the corpus"""
import tarfile,re,collections,html,csv,pickle
B='/home/claude/fresh_20261223/'; tf=tarfile.open(B+'ext_ref/ReF-v1.0.2.tar.gz','r|gz'); an=re.compile(rb'<(?:tok_anno|anno)\b(.*?)</(?:tok_anno|anno)>',re.S); at=lambda k:re.compile(rb'<'+k+rb'\s+tag="([^"]*)"'); L=at(b'lemma'); A=re.compile(rb'\bascii="([^"]*)"')
W={'stars':r'^(stern|gestirn|planet|zeichen|himmel|mond|sonne|saturn|jupiter|mars|venus|merkur|widder|stier|zwilling|krebs|l.we|jungfrau|waage|skorpion|sch.tze|steinbock|wassermann|fisch|sph.re|zirkel|grad|finsternis|konstellation)$','baths':r'^(bad|baden|badestube|wildbad|wasser|warm|schwitzen|schwei(ss|ß)|wanne|quelle|brunnen|schrepfen|schr.pfen|laugen?|bader)$','women':r'^(frau|weib|geb.ren|geburt|schwanger|kind|mutter|hebamme|menstruation|menstruum|bl.digkeit|br.ste?|brust|milch|s.ugen|same|empfangen|geb.rmutter|frauenzeit|scham|nachgeburt|unfruchtbar|fruchtbar)$'}
R=[]
for m in tf:
    if not m.name.endswith('.xml'): continue
    x=tf.extractfile(m).read(); c=collections.Counter(); 
    for b in an.findall(x):
        l=L.search(b)
        if l: c[html.unescape(l.group(1).decode('utf8','replace')).strip().lower()]+=1
    n=sum(c.values()); h=re.sub(r'\s+',' ',re.sub(r'<[^>]+>',' ',(x[:9000].split(b'<token')[0]).decode('utf8','replace')))
    hd=re.findall(r'(?:Text|text|title|Titel|name|topic|Textart|date|time)[^\n]{0,120}',x[:6000].decode('utf8','replace'))[:0]
    if n: R.append([m.name.split('/')[-1],n]+[round(1000*sum(v for w,v in c.items() if re.match(p,w))/n,1) for p in W.values()]+[h[:260]])
pickle.dump(R,open(B+'work/t103_scan.pkl','wb'))
for i,k in enumerate(W):
    print('==',k); [print(r[0],r[1],r[2+i],'|',r[5][:200]) for r in sorted(R,key=lambda r:-r[2+i])[:12]]
print(len(R),'texts')
