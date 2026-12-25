"""Instrument V2 (S_seq) for frozen K2. Phase 1 gate on Georgenberg non-herbal (two control pairs); Phase 2 only if gate passes
AND argv PHASE == 2. Usage: python3 -I k2_seq.py KEYDIR LAT_HERBAL.pkl GEORG.md SLIM.json PHASE OUT.pkl"""
import sys, os, re, json, random, copy, pickle, collections, math, statistics as st
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import k2_engine as E
from latin_norm import norm
keydir, latp, gmd, slim, phase, outp = sys.argv[1:7]
K = E.load(keydir); latseq = pickle.load(open(latp, 'rb')); vocab = collections.Counter(latseq)
SEED = 20261221; NDRAW = 100; CAP = 4
# ---- Latin sequence model (herbal Georgenberg only) ----
uni = vocab; big = collections.Counter(zip(latseq, latseq[1:])); V = len(uni); N = len(latseq)
def lpu(b): return math.log((uni.get(b, 0) + 0.1) / (N + 0.1 * V))
def lpi(a, b): return math.log(0.7 * (big.get((a, b), 0) + 0.1) / (uni.get(a, 0) + 0.1 * V) + 0.3 * (uni.get(b, 0) + 0.1) / (N + 0.1 * V))
# ---- band null (same as k2_test) ----
use = collections.Counter()
for w, n in vocab.items():
    if w in K['nom']: use[('nom', w)] += n; continue
    for l, c in K['end']:
        if w.endswith(l) and len(w) > len(l): use[('end', l)] += n; break
    for l, c in K['onset']:
        if l != 'VOWEL' and w.startswith(l): use[('onset', l)] += n; break
    g = E.enc_word(w, K)[1][1]
    for l, c in K['gal']:
        if c == g: use[('gal', l)] += n; break
def band_shuffle(K, rng, B=3):
    S = copy.deepcopy(K)
    for name in ('onset', 'gal', 'end'):
        items = [x for x in S[name] if x[0] != 'VOWEL']; items.sort(key=lambda x: (-use[(name, x[0])], x[0])); new = []
        for i in range(0, len(items), B):
            blk = items[i:i+B]; codes = [c for _, c in blk]; rng.shuffle(codes); new += [(l, c) for (l, _), c in zip(blk, codes)]
        S[name] = new + [x for x in S[name] if x[0] == 'VOWEL']
        if name in ('gal', 'end'): S[name].sort(key=lambda x: -len(x[0]))
    nom = sorted([(l, c) for l, c in S['nom'].items() if not c.endswith('+')], key=lambda x: (-use[('nom', x[0])], x[0])); newn = {}
    for i in range(0, len(nom), B):
        blk = nom[i:i+B]; codes = [c for _, c in blk]; rng.shuffle(codes); newn.update({l: c for (l, _), c in zip(blk, codes)})
    S['nom'] = {**{l: c for l, c in S['nom'].items() if c.endswith('+')}, **newn}
    return S
def full_shuffle(K, rng):
    S = copy.deepcopy(K)
    for name in ('onset', 'gal', 'end'):
        items = [x for x in S[name] if x[0] != 'VOWEL']; codes = [c for _, c in items]; rng.shuffle(codes)
        S[name] = [(l, c) for (l, _), c in zip(items, codes)] + [x for x in S[name] if x[0] == 'VOWEL']
        if name in ('gal', 'end'): S[name].sort(key=lambda x: -len(x[0]))
    nom = {l: c for l, c in S['nom'].items() if not c.endswith('+')}; codes = list(nom.values()); rng.shuffle(codes)
    S['nom'] = {**{l: c for l, c in S['nom'].items() if c.endswith('+')}, **dict(zip(nom, codes))}
    return S
rng = random.Random(SEED); NULLK = [band_shuffle(K, rng) for _ in range(NDRAW)]
IDX_T = E.build_index(vocab, K); IDX_N = [E.build_index(vocab, k) for k in NULLK]
def sseq(tokens, Kx, idx):
    res = E.decrypt(tokens, Kx, idx)
    C = [[c[0].split() for c in cands[:CAP]] for _, cands in res]
    tot, n = 0.0, 0
    for a, b in zip(C, C[1:]):
        if not a or not b: continue
        best = max(lpi(x[-1], y[0]) - lpu(y[0]) for x in a for y in b)
        tot += best; n += 1
    return tot / n if n else float('nan'), n
def score(tokens, label):
    o, npairs = sseq(tokens, K, IDX_T); nl = [sseq(tokens, k, i)[0] for k, i in zip(NULLK, IDX_N)]
    m, sd = st.mean(nl), st.pstdev(nl); tail = (1 + sum(x >= o for x in nl)) / (1 + len(nl))
    r = dict(label=label, N=len(tokens), pairs=npairs, obs=o, mean=m, sd=sd, effect=o - m, ratio=(o - m) / sd if sd else float('nan'), tail=tail)
    print(f"{label:44s} N={len(tokens):6d} pairs={npairs:5d}  S_seq {o:.4f}  null {m:.4f} ± {sd:.4f}  effect {o-m:+.4f}  ratio {r['ratio']:6.2f}  tail {tail:.3f}", flush=True)
    return r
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
R = {}
ws = georg_nonherbal()
for tag, (a, b, seed) in {'pair1': (0, 10000, 7), 'pair2': (40000, 50000, 8)}.items():
    lat = ws[a:b]; POS = E.encrypt(lat, K); NEG = E.encrypt(lat, full_shuffle(K, random.Random(seed)))
    n = min(len(POS), len(NEG)); POS, NEG = POS[:n], NEG[:n]
    R[tag] = {'P+': score(POS, f'{tag} P+ right-key ciphertext'), 'N-': score(NEG, f'{tag} N- wrong-key (seed {seed}) read with K2')}
    if tag == 'pair1':
        R['power'] = {}
        for fr in (0.05, 0.10, 0.20, 0.30, 0.50):
            r2 = random.Random(int(fr * 1000)); mix = [p if r2.random() < fr else q for p, q in zip(POS, NEG)]
            R['power'][fr] = score(mix, f'pair1 mix f={fr:.2f}')
gate = all(R[t]['P+']['ratio'] >= 2 and abs(R[t]['N-']['ratio']) < 2 for t in ('pair1', 'pair2'))
R['gate'] = gate; print('GATE (both pairs):', 'PASS' if gate else 'FAIL', flush=True)
if phase == '2' and gate:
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
