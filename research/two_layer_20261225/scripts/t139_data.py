"""T139 data: running text (ZL3b) of hand 1, language A: early plant pages, late plant pages, jar pages, by sheet"""
import csv,re,collections
B='/home/claude/fresh_20261223/'; OK=re.compile('[a-wyz]+')
def load():
    H={}
    for l in open(B+'ext_zl3b/ZL3b-n.txt',encoding='latin-1'):
        m=re.match(r'<(f\d+[rv]\d*)>\s+<! (.*)>',l)
        if m: H[m[1]]=dict(x.split('=') for x in re.findall(r'\$\w=\w+',m[2])) if 0 else {k:v for k,v in re.findall(r'\$(\w)=(\w+)',m[2])}
    LAY=list(csv.DictReader(open(B+'review_v1/pack1/texts/layout.tsv'),delimiter='\t')); T=[l.split() for l in open(B+'review_v1/pack1/texts/manuscript.txt').read().split('\n')[:len(LAY)]]
    P=collections.OrderedDict()
    for a,l in zip(LAY,T): P.setdefault(a['folio'],[]).append((int(a['paragraph_start']),l))
    S={'early':collections.OrderedDict(),'late':collections.OrderedDict(),'jars':collections.OrderedDict()}; skip=[]
    for f,ls in P.items():
        h=H.get(f) or next((H[k] for k in H if re.fullmatch(re.escape(f)+r'\d*',k)),None)
        if h is None: skip.append(f); continue
        if h.get('L')!='A' or h.get('H')!='1': continue
        n=int(re.match(r'f(\d+)',f)[1]); g='jars' if h['I']=='P' else 'late' if h['I']=='H' and n>=87 else 'early' if h['I']=='H' else None
        if g: S[g].setdefault(h['Q']+h['B'],collections.OrderedDict())[f]=ls
    return S,skip
if __name__=='__main__':
    S,skip=load(); print('not placed',skip)
    for g,d in S.items(): print(g,len(d),'sheets',sum(len(p) for p in d.values()),'sides',sum(1 for p in d.values() for ls in p.values() for _,l in ls for w in l if OK.fullmatch(w)),'vords'); print({k:(list(p)[0:4],sum(1 for ls in p.values() for _,l in ls for w in l if OK.fullmatch(w))) for k,p in d.items()})
