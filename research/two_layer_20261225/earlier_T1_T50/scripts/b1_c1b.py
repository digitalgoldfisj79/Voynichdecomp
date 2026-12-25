"""B1: frequency-band null for K1 coverage. C1b: formula crib on line 2. Usage: python3 -I b1_c1b.py KEYDIR LAT.pkl SLIM.json GEORG.md"""
import sys, os, re, json, random, collections, copy, pickle, statistics as st
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import k1_engine as E
keydir, lat, slim, gmd = sys.argv[1:5]
K = E.load(keydir); latw = pickle.load(open(lat, 'rb')); vocab = collections.Counter(latw)
VW, lines = E.vms_herbal(slim)
# usage counts per table entry
use = collections.Counter()
for w, n in vocab.items():
    if w in K['nom']: use[('nom', w)] += n; continue
    c, parts = E.enc_word(w, K)
    for l, cc in K['onset']:
        if cc == parts[0]: use[('onset', l)] += n; break
    for l, cc in K['gal']:
        if cc == parts[1]: use[('gal', l)] += n; break
    for l, cc in K['end']:
        if cc == parts[3]: use[('end', l)] += n; break
def coverage(Kx):
    idx = E.build_index(vocab, Kx); res = E.decrypt(VW, Kx, idx)
    return sum(1 for v, c in res if c) / len(res)
def band_shuffle(K, rng, B=3):
    S = copy.deepcopy(K)
    for name in ('onset', 'gal', 'end'):
        items = [x for x in S[name] if x[0] != 'VOWEL']
        items.sort(key=lambda x: -use[(name, x[0])])
        new = []
        for i in range(0, len(items), B):
            blk = items[i:i+B]; codes = [c for _, c in blk]; rng.shuffle(codes); new += [(l, c) for (l, _), c in zip(blk, codes)]
        S[name] = new + [x for x in S[name] if x[0] == 'VOWEL']
        if name in ('gal', 'end'): S[name].sort(key=lambda x: -len(x[0]))
    nom = [(l, c) for l, c in S['nom'].items() if not c.endswith('+')]
    nom.sort(key=lambda x: -use[('nom', x[0])]); newn = {}
    for i in range(0, len(nom), B):
        blk = nom[i:i+B]; codes = [c for _, c in blk]; rng.shuffle(codes); newn.update({l: c for (l, _), c in zip(blk, codes)})
    S['nom'] = {**{l: c for l, c in S['nom'].items() if c.endswith('+')}, **newn}
    return S
rng = random.Random(20261221); real = coverage(K)
sh = [coverage(band_shuffle(K, rng)) for _ in range(30)]
m, sd = st.mean(sh), st.pstdev(sh)
print(f"B1 band-shuffle: K1 {real:.4f}  null {m:.4f} ± {sd:.4f}  effect {real-m:+.4f}  ratio {(real-m)/sd:.2f}  rank {1+sum(x>=real for x in sh)}/31")
# ---- C1b line 2 ----
d = json.load(open(slim)); fnum = lambda f: int(re.match(r'f(\d+)', f).group(1))
herb = lambda f: (1 <= fnum(f) <= 57 and f != 'f57v') or fnum(f) in (65, 66)
pages = {}
for fol, L in d['pages'].items():
    if not herb(fol): continue
    lns = []
    for ln in sorted(L, key=lambda x: int(re.match(r'\d+', x).group(0)) if re.match(r'\d+', x) else 9999):
        t = L[ln].get('t', {}).get('ZLZB')
        if t: lns.append((L[ln].get('u', ''), [w for w in re.split(r'[ .]+', t) if w and re.fullmatch(r'[a-z]+', w)]))
    i1 = next((i for i, (u, ws) in enumerate(lns) if u.startswith('@P')), None)
    if i1 is None or i1 + 1 >= len(lns): continue
    l2 = lns[i1 + 1][1]
    others = [ws for i, (u, ws) in enumerate(lns) if i not in (i1, i1 + 1) and len(ws) >= 6]
    if len(l2) >= 6 and others: pages[fol] = (l2, others)
POS = (4, 5, 6)
S1 = lambda U, W: sum(1 for u in U if any(len(u) >= p and u[p-1] == W for p in POS))
def S2(U):
    c = collections.Counter()
    for u in U:
        for t in {u[p-1] for p in POS if len(u) >= p}: c[t] += 1
    return c.most_common(1)[0]
units = [p[0] for p in pages.values()]; r2 = random.Random(20261221)
o1, (w2, o2) = S1(units, 'daiin'), S2(units); n1, n2 = [], []
for _ in range(2000):
    U = [r2.choice(p[1]) for p in pages.values()]; n1.append(S1(U, 'daiin')); n2.append(S2(U)[1])
for lab, o, n in (('S1 daiin', o1, n1), (f'S2 best={w2}', o2, n2)):
    mm, ss = st.mean(n), st.pstdev(n)
    print(f"C1b line2 {lab}: obs {o}  null {mm:.2f} ± {ss:.2f}  effect {o-mm:+.2f}  ratio {(o-mm)/ss:.2f}  tail {(1+sum(x>=o for x in n))/2001:.4f}  units {len(units)}")
