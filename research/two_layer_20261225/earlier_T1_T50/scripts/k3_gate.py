"""K3 gate: instruments V2 (sequence gain) and V3 (size-adjusted coverage), band null over all six tables.
Phase 2 only if BOTH instruments pass on BOTH control pairs and PHASE==2.
Usage: python3 -I k3_gate.py KEYDIR LAT_HERBAL.pkl GEORG.md SLIM.json PHASE OUT.pkl"""
import sys, os, re, json, random, copy, pickle, collections, math, statistics as st
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import k3_engine as E
from latin_norm import norm
keydir, latp, gmd, slim, phase, outp = sys.argv[1:7]
K = E.load(keydir); latseq = pickle.load(open(latp, 'rb')); vocab = collections.Counter(latseq)
SEED = 20261221; NDRAW = 100; CAP = 4
uni = vocab; big = collections.Counter(zip(latseq, latseq[1:])); V = len(uni); N = len(latseq)
lpu = lambda b: math.log((uni.get(b, 0) + 0.1) / (N + 0.1 * V))
lpi = lambda a, b: math.log(0.7 * (big.get((a, b), 0) + 0.1) / (uni.get(a, 0) + 0.1 * V) + 0.3 * (uni.get(b, 0) + 0.1) / (N + 0.1 * V))
# usage ranks
use = collections.Counter(); letters = collections.Counter()
for w, n in vocab.items():
    for ch in w: letters[ch] += n
    if w in K['nom']: use[('nom', w)] += n; continue
    for l, c in K['end']:
        if w.endswith(l) and len(w) > len(l): use[('end', l)] += n; break
    for l, c in K['onset']:
        if l != 'VOWEL' and w.startswith(l): use[('onset', l)] += n; break
    g = E.enc_word(w, K)[1][1]
    for l, c in K['gal']:
        if c == g: use[('gal', l)] += n; break
for l in K['med']: use[('med', l)] = letters[l]
for l in K['vow']: use[('vow', l)] = letters[l]
def _band(items, name, rng, B):
    items = sorted(items, key=lambda x: (-use[(name, x[0])], x[0])); new = []
    for i in range(0, len(items), B):
        blk = items[i:i+B]; codes = [c for _, c in blk]; rng.shuffle(codes); new += [(l, c) for (l, _), c in zip(blk, codes)]
    return new
def band_shuffle(K, rng, B=3):
    S = copy.deepcopy(K)
    for name in ('onset', 'gal', 'end'):
        S[name] = _band([x for x in S[name] if x[0] != 'VOWEL'], name, rng, B) + [x for x in S[name] if x[0] == 'VOWEL']
        if name in ('gal', 'end'): S[name].sort(key=lambda x: -len(x[0]))
    S['nom'] = {**{l: c for l, c in S['nom'].items() if c.endswith('+')}, **dict(_band([(l, c) for l, c in S['nom'].items() if not c.endswith('+')], 'nom', rng, B))}
    for name in ('med', 'vow'): S[name] = dict(_band(list(S[name].items()), name, rng, B))
    return S
def full_shuffle(K, rng):
    S = copy.deepcopy(K)
    for name in ('onset', 'gal', 'end'):
        items = [x for x in S[name] if x[0] != 'VOWEL']; codes = [c for _, c in items]; rng.shuffle(codes)
        S[name] = [(l, c) for (l, _), c in zip(items, codes)] + [x for x in S[name] if x[0] == 'VOWEL']
        if name in ('gal', 'end'): S[name].sort(key=lambda x: -len(x[0]))
    nom = {l: c for l, c in S['nom'].items() if not c.endswith('+')}; codes = list(nom.values()); rng.shuffle(codes)
    S['nom'] = {**{l: c for l, c in S['nom'].items() if c.endswith('+')}, **dict(zip(nom, codes))}
    for name in ('med', 'vow'):
        ks = list(S[name]); codes = [S[name][k] for k in ks]; rng.shuffle(codes); S[name] = dict(zip(ks, codes))
    return S
rng = random.Random(SEED); NULLK = [band_shuffle(K, rng) for _ in range(NDRAW)]
IDX_T = E.build_index(vocab, K); IDX_N = [E.build_index(vocab, k) for k in NULLK]
SZ_T = len(IDX_T); SZ_N = [len(i) for i in IDX_N]
def both(tokens, Kx, idx):
    res = E.decrypt(tokens, Kx, idx)
    cov = sum(1 for _, c in res if c) / len(tokens)
    C = [[c[0].split() for c in cands[:CAP]] for _, cands in res]; tot, n = 0.0, 0
    for a, b in zip(C, C[1:]):
        if a and b: tot += max(lpi(x[-1], y[0]) - lpu(y[0]) for x in a for y in b); n += 1
    return cov, (tot / n if n else float('nan'))
def score(tokens, label):
    oc, os_ = both(tokens, K, IDX_T); nl = [both(tokens, k, i) for k, i in zip(NULLK, IDX_N)]
    nc = [x[0] for x in nl]; ns = [x[1] for x in nl]
    m2, sd2 = st.mean(ns), st.pstdev(ns); r2 = (os_ - m2) / sd2; t2 = (1 + sum(x >= os_ for x in ns)) / (1 + len(ns))
    mx, my = st.mean(SZ_N), st.mean(nc)
    b = sum((x - mx) * (y - my) for x, y in zip(SZ_N, nc)) / sum((x - mx) ** 2 for x in SZ_N); a = my - b * mx
    res = [y - (a + b * x) for x, y in zip(SZ_N, nc)]; sd3 = st.pstdev(res); e3 = oc - (a + b * SZ_T); r3 = e3 / sd3
    t3 = (1 + sum(r >= e3 for r in res)) / (1 + len(res))
    print(f"{label:40s} N={len(tokens):6d} | V2 S_seq {os_:.4f} null {m2:.4f}±{sd2:.4f} eff {os_-m2:+.4f} ratio {r2:6.2f} tail {t2:.3f} | V3 cov {oc:.4f} eff {e3:+.4f} SD {sd3:.4f} ratio {r3:6.2f} tail {t3:.3f}", flush=True)
    return dict(label=label, N=len(tokens), V2=dict(obs=os_, mean=m2, sd=sd2, effect=os_ - m2, ratio=r2, tail=t2), V3=dict(obs=oc, effect=e3, sd=sd3, ratio=r3, tail=t3))
def georg_nonherbal():
    txt = open(gmd, encoding='utf-8').read(); blocks = re.split(r'\n# (\d{3}[rv]\w*)\n', txt); ws = []
    for i in range(1, len(blocks) - 1, 2):
        f = int(blocks[i][:3])
        if 18 <= f <= 50 or 100 <= f <= 126: continue
        started = False
        for L in blocks[i+1].split('\n'):
            s = L.strip()
            if s.startswith(('Confidence:', 'Top:')): started = True; continue
            if not started: continue
            if s.startswith(('Notes:', 'Margins:')): break
            if not s or s.startswith(('Content:', 'Layout', 'Col.')): continue
            s = re.sub(r'\|[^|]*\|', ' ', s); s = re.sub(r'\([^)]*\)', ' ', s); s = re.sub(r'^\d+\s+', '', s); s = re.sub(r'\[\?\]|[\[\]?]', '', s)
            ws += [norm(w) for w in re.split(r"[\s·,.;:/]+", s) if norm(w)]
    return ws
R = {}; ws = georg_nonherbal()
print(f'K3 image {SZ_T} codes; null images {st.mean(SZ_N):.0f} ± {st.pstdev(SZ_N):.0f}', flush=True)
for tag, (a0, b0, seed) in {'pair1': (0, 10000, 7), 'pair2': (40000, 50000, 8)}.items():
    lat = ws[a0:b0]; POS = E.encrypt(lat, K); NEG = E.encrypt(lat, full_shuffle(K, random.Random(seed)))
    n = min(len(POS), len(NEG)); POS, NEG = POS[:n], NEG[:n]
    R[tag] = {'P+': score(POS, f'{tag} P+ right-key'), 'N-': score(NEG, f'{tag} N- wrong-key seed {seed}')}
    if tag == 'pair1':
        R['power'] = {}
        for fr in (0.05, 0.10, 0.20, 0.30, 0.50):
            r2 = random.Random(int(fr * 1000)); mix = [p if r2.random() < fr else q for p, q in zip(POS, NEG)]
            R['power'][fr] = score(mix, f'pair1 mix f={fr:.2f}')
gate = {ins: all(R[t]['P+'][ins]['ratio'] >= 2 and abs(R[t]['N-'][ins]['ratio']) < 2 for t in ('pair1', 'pair2')) for ins in ('V2', 'V3')}
R['gate'] = gate; print('GATE:', gate, '->', 'PASS' if all(gate.values()) else 'FAIL', flush=True)
if phase == '2' and all(gate.values()):
    d = json.load(open(slim)); fnum = lambda f: int(re.match(r'f(\d+)', f).group(1))
    def sect(pred):
        W = []
        for fol in sorted(d['pages'], key=fnum):
            if not pred(fol): continue
            for ln, rec in d['pages'][fol].items():
                t = rec.get('t', {}).get('ZLZB')
                if t: W += [w for w in re.split(r'[ .]+', t) if w and re.fullmatch(r'[a-z]+', w)]
        return W
    R['stars'] = score(sect(lambda f: 103 <= fnum(f) <= 116), 'PRIMARY Stars/recipes f103-f116')
    R['pharma'] = score(sect(lambda f: fnum(f) in (88, 89, 99, 100, 101, 102)), 'SECONDARY pharmaceutical')
    R['herbal_fitted'] = score(sect(lambda f: (1 <= fnum(f) <= 57 and f != 'f57v') or fnum(f) in (65, 66)), 'descriptive: herbal (fitted)')
elif phase == '2':
    print('Phase 2 NOT run: gate failed.')
pickle.dump(R, open(outp, 'wb'))
