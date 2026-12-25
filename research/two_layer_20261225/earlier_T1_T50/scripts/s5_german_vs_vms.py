"""s5 (DESCRIPTIVE register): German vs Voynich herbal — onset classes, function-word mass, top words. No key, no hypothesis test.
Usage: python3 -I s5_german_vs_vms.py GART ENIKEL S3PKL OUTCSV"""
import sys, os, re, pickle, collections, csv
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from german_norm import tokens
G = tokens(open(sys.argv[1], encoding='utf-8').read()); N = tokens(open(sys.argv[2], encoding='utf-8').read())
V = pickle.load(open(sys.argv[3], 'rb'))['VW']
def v_onset(w):
    for p in ('qo', 'q', 'cth', 'ckh', 'cph', 'cfh', 'ch', 'sh', 'o', 'd', 's', 'y', 'k', 't', 'p', 'f', 'a', 'l', 'r', 'e', 'c', 'i', 'm', 'n', 'g', 'x'):
        if w.startswith(p): return p
    return 'other'
def v_final(w):
    for f in ('aiin', 'ain', 'iin', 'in', 'dy', 'y', 'ol', 'al', 'l', 'or', 'ar', 'r', 'am', 'm', 's', 'o', 'd'):
        if w.endswith(f): return f
    return 'other'
rows = []
def share(c, n, k=12): return [(a, round(b / n * 100, 1)) for a, b in c.most_common(k)]
nv = len(V)
print(f'VOYNICH herbal tokens {nv}, types {len(set(V))}')
print('  onset classes:', share(collections.Counter(map(v_onset, V)), nv, 16))
print('  final classes (fine):', share(collections.Counter(map(v_final, V)), nv, 16))
CV = collections.Counter(V)
print('  top 30:', ', '.join(f'{w}:{k}' for w, k in CV.most_common(30)))
for name, ws in (('VOYNICH', V), ('GART', G), ('ENIKEL', N)):
    C = collections.Counter(ws); n = len(ws)
    print(f'{name:8s} top1 {C.most_common(1)[0][1]/n*100:.1f}%  top10 {sum(k for _,k in C.most_common(10))/n*100:.1f}%  top50 {sum(k for _,k in C.most_common(50))/n*100:.1f}%  hapax-token {sum(k for k in C.values() if k==1)/n*100:.1f}%  mean len {sum(map(len,ws))/n:.2f}')
    for r, (w, k) in enumerate(C.most_common(40), 1): rows.append(dict(text=name, rank=r, word=w, count=k, share_pct=round(k / n * 100, 3)))
dv = collections.Counter(w for w in V if w.startswith('d'))
print('  Voynich d-initial share', f'{sum(dv.values())/nv*100:.1f}%', 'top:', dv.most_common(8))
yv = collections.Counter(w for w in V if w.startswith('y'))
print('  Voynich y-initial share', f'{sum(yv.values())/nv*100:.1f}%', 'top:', yv.most_common(8))
with open(sys.argv[4], 'w', newline='') as f:
    wr = csv.DictWriter(f, fieldnames=['text', 'rank', 'word', 'count', 'share_pct']); wr.writeheader(); wr.writerows(rows)
