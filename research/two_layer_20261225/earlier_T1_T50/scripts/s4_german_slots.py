"""s4: German (Gart 1487 OCR, Enikel 1397) ending/onset classes vs Voynich herbal. Usage: python3 -I s4_german_slots.py GART ENIKEL S3PKL OUTDIR"""
import sys, os, re, pickle, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from german_norm import tokens
gart_p, en_p, s3p, out = sys.argv[1:5]
G = tokens(open(gart_p, encoding='utf-8').read()); N = tokens(open(en_p, encoding='utf-8').read())
pickle.dump(dict(gart=G, enikel=N), open(f'{out}/german_tokens.pkl', 'wb'))
V = pickle.load(open(s3p, 'rb'))['vtab']; VN = sum(V.values())
def ltab(ws):
    t = collections.Counter()
    for w in ws:
        m = re.search(r'([aeiouy]?)([^aeiouy]*)$', w); Vv, C = m.groups()
        C = 'ch' if C.endswith('ch') else (C[-1:] if C else '')
        t[(Vv, C)] += 1
    return t
for name, ws in (('GART 1487 (herbal, OCR)', G), ('ENIKEL 1397 (verse chronicle, diplomatic)', N)):
    t = ltab(ws); n = len(ws); Cw = collections.Counter()
    for (v, c), k in t.items(): Cw[c] += k
    print(f'\n{name}: tokens {n}, types {len(set(ws))}')
    print('  top words:', ', '.join(f'{w}:{k}' for w, k in collections.Counter(ws).most_common(30)))
    print('  final-consonant class shares: ' + ', '.join(f"{c or '∅(vowel)'} {k/n*100:.1f}" for c, k in Cw.most_common(12)))
    LV = ['a', 'e', 'i', 'o', 'u', 'y', '']; LC = ['n', 'r', 't', 's', 'ch', 'm', 'l', 'd', 'z', 'f', 'g', 'c', 'h', 'k', 'w', '']
    print('       ' + ''.join(f'{c or "∅":>6s}' for c in LC))
    for v in LV:
        print(f'  {v or "∅":>4s} ' + ''.join(f'{t[(v,c)]/n*100:6.1f}' for c in LC))
    ini = collections.Counter(w[0] for w in ws if w)
    pre = collections.Counter(next((p for p in ('ver', 'zer', 'ge', 'be', 'ent', 'vnd', 'der', 'die', 'das', 'den', 'dem') if w.startswith(p)), '-') for w in ws)
    print('  initial letters:', ', '.join(f'{k} {v/n*100:.1f}' for k, v in ini.most_common(14)))
    print('  d-articles (der/die/das/den/dem) share:', f"{sum(pre[p] for p in ('der','die','das','den','dem'))/n*100:.1f}%", ' prefixes ge/ver/be/zer/ent:', f"{sum(pre[p] for p in ('ge','ver','be','zer','ent'))/n*100:.1f}%", ' vnd:', f"{pre['vnd']/n*100:.1f}%")
VC = collections.Counter()
for (v, c), k in V.items(): VC[c] += k
print(f"\nVOYNICH herbal final classes: " + ', '.join(f"{c or '∅'} {k/VN*100:.1f}" for c, k in VC.most_common()))
