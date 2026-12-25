"""T92 step 1: spelling -> dictionary word, from every hand-tagged text in ReF 1.0.2."""
import tarfile, re, collections, pickle, html, sys, time
B='/home/claude/fresh_20261223/'; T0=time.time(); tf=tarfile.open(B+'ext_ref/ReF-v1.0.2.tar.gz','r|gz'); D=collections.defaultdict(collections.Counter); per={}
an=re.compile(rb'<(?:tok_anno|anno|mod|tok_mod)\b(.*?)</(?:tok_anno|anno|mod|tok_mod)>',re.S); at=lambda k:re.compile(rb'<'+k+rb'\s+tag="([^"]*)"'); L,P=at(b'lemma'),at(b'pos'); A=re.compile(rb'\bascii="([^"]*)"')
def norm(w):
    w=w.lower().replace('=','').replace('ß','sz'); return re.sub(r'[^\w]','',w)
n=0
for m in tf:
    if not m.name.endswith('.xml'): continue
    x=tf.extractfile(m).read(); k=0
    for b in an.findall(x):
        a=A.search(b); l=L.search(b); p=P.search(b)
        if not(a and p): continue
        w=norm(html.unescape(a.group(1).decode('utf8','replace'))); 
        if w: D[w][(html.unescape(l.group(1).decode('utf8','replace')).strip() if l else '', p.group(1).decode())]+=1; k+=1
    per[m.name.split('/')[-1]]=k; n+=1
    if n<=2: print(m.name,len(x),k,x[x.find(b'<token'):][:900].decode('utf8','replace'),flush=True)
pickle.dump((dict(D),per),open(B+'work/t92_dict.pkl','wb')); print(n,'texts',sum(per.values()),'words',len(D),'spellings',round(time.time()-T0),'s')
