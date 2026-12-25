import tarfile,re,collections,html,pickle
B='/home/claude/fresh_20261223/'; tf=tarfile.open(B+'ext_ref/ReF-v1.0.2.tar.gz','r|gz'); an=re.compile(rb'<tok_anno\b(.*?)</tok_anno>',re.S); at=lambda k:re.compile(rb'<'+k+rb'\s+tag="([^"]*)"'); L=at(b'lemma'); P=at(b'pos'); A=re.compile(rb'\bascii="([^"]*)"')
W=re.compile(r'^(maria|gabriel|engel|t(a|h)u|thau|jordan|taufen?|gedeon|gideon|vlies|rebecca|rebekka|brunn(en|e)?|gnade|empfangen|jungfrau|magd|geist|gebären|waschen|flieszen|quelle|gruoz|grusz|grüszen|wasser|moses|busch|johannes|aaron|gerte|rute)$',re.I)
R=[];S={}
for m in tf:
    if not m.name.endswith('.xml'): continue
    x=tf.extractfile(m).read(); h=x[:9000].decode('utf8','replace'); g=lambda k:(re.search(rf'^\s*{k}:\s*(.*)$',h,re.M) or [0,'-'])[1].strip(); c=collections.Counter(); T=[]
    u=lambda z:html.unescape(z.group(1).decode('utf8','replace')).strip() if z else ''
    for b in an.findall(x):
        l,p,a=u(L.search(b)),u(P.search(b)),u(A.search(b)); c[l]+=1; T.append((l,p,a))
    n=len(T); k=sum(v for w,v in c.items() if W.match(w)); core=sum(v for w,v in c.items() if re.match(r'^(maria|gabriel|engel|thau|jordan|taufen?|gedeon|gideon|vlies|brunn(en|e)?|jungfrau|magd)$',w,re.I))
    R.append((round(1000*core/max(n,1),1),round(1000*k/max(n,1),1),m.name.split('/')[-1][:4],n,g('time'),g('date'),g('text')[:70],g('text-type')[:30],g('language-area'),[(w,v) for w,v in c.most_common() if W.match(w)][:9])); S[m.name.split('/')[-1][:4]]=T
pickle.dump(S,open(B+'work/t105_all_ref.pkl','wb')); R.sort(reverse=True); pickle.dump(R,open(B+'work/t105_scan.pkl','wb'))
for r in [r for r in R if r[4][:2] in('14','15')][:22]: print(*r,sep=' | ')
