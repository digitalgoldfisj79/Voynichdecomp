"""T86 helper: load the three German medical books from Jochen Steffens' zip, normalise spelling, list the vocabulary."""
import re, unicodedata, collections, sys
D='/home/claude/fresh_20261223/ext_ortolf/mhd/'
F=dict(ortolf='OrtloffvonBaierlandbis149.txt',admont='Admonter_Bartholomaeus_Originaltext_ohne_Anmerkungen_ohne_Zeilennummern_v4.txt',breslau='breslauer_Arzneibuch_14_JKahrhundert.txt')
def norm(w):
    w=unicodedata.normalize('NFKD',w.lower()); w=''.join(c for c in w if not unicodedata.combining(c))
    for a,b in (('ß','sz'),('ſ','s'),('ꝺ','d'),('δ','d'),('y','i'),('v','u'),('w','u'),('j','i')): w=w.replace(a,b)
    return re.sub(r'[^a-z]','',w)
def words(k):
    t=open(D+F[k],encoding='utf8').read().lstrip('\ufeff')
    t=re.sub(r'\((\w+)\)',r'\1',t); t=re.sub(r'[=\-¬⸗]\s*\n\s*','',t)
    return [(m.group(),norm(m.group())) for m in re.finditer(r'[^\W\d_]+(?:[\u0300-\u036f]+[^\W\d_]*)*',t)]
if __name__=='__main__':
    for k in F:
        W=[n for _,n in words(k) if n]; c=collections.Counter(W); print('\n##',k,len(W),len(c)); print(' '.join(f'{w}:{n}' for w,n in c.most_common() if n>=(5 if k=='breslau' else 4) and len(w)>2))
