"""K2-H test (pre-registered). Phase 1 known-answer on Georgenberg non-herbal Latin; Phase 2 held-out Voynich sections.
Usage: python3 -I k2_test.py KEYDIR LAT_HERBAL.pkl GEORG.md SLIM.json PHASE(1|2) OUT.pkl"""
import sys, os, re, json, random, copy, pickle, collections, statistics as st
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import k2_engine as E
from latin_norm import norm
keydir, latp, gmd, slim, phase, outp = sys.argv[1:7]
K = E.load(keydir); vocab = collections.Counter(pickle.load(open(latp, 'rb')))
SEED = 20261221; NDRAW = 100

# --- usage ranks for the band null (Latin side) ---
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
        items = [x for x in S[name] if x[0] != 'VOWEL']; items.sort(key=lambda x: (-use[(name, x[0])], x[0]))
        new = []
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
rng = random.Random(SEED)
NULLK = [band_shuffle(K, rng) for _ in range(NDRAW)]
IDX_TRUE = E.build_index(vocab, K); IDX_NULL = [E.build_index(vocab, k) for k in NULLK]
def cov(tokens, Kx, idx): return sum(1 for v, c in E.decrypt(tokens, Kx, idx) if c) / len(tokens)
def score(tokens, label):
    o = cov(tokens, K, IDX_TRUE); n = [cov(tokens, k, i) for k, i in zip(NULLK, IDX_NULL)]
    m, sd = st.mean(n), st.pstdev(n); tail = (1 + sum(x >= o for x in n)) / (1 + len(n))
    r = dict(label=label, N=len(tokens), obs=o, mean=m, sd=sd, effect=o - m, ratio=(o - m) / sd if sd else float('nan'), tail=tail)
    print(f"{label:42s} N={len(tokens):6d}  K2 {o:.4f}  null {m:.4f} ± {sd:.4f}  effect {o-m:+.4f}  ratio {r['ratio']:6.2f}  tail {tail:.3f}")
    return r
R = {}
if phase == '1':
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
    lat = ws[:10000]
    print('Georgenberg non-herbal tokens available', len(ws), '- using', len(lat))
    POS = E.encrypt(lat, K)
    NEGK = full_shuffle(K, random.Random(7)); NEG = E.encrypt(lat, NEGK)
    n = min(len(POS), len(NEG)); POS, NEG = POS[:n], NEG[:n]
    R['P+'] = score(POS, 'P+  K2-enciphered Georgenberg non-herbal')
    R['N-'] = score(NEG, 'N-  shuffled-key-enciphered, read with K2')
    R['power'] = {}
    for fr in (0.02, 0.05, 0.10, 0.20, 0.30):
        r2 = random.Random(int(fr * 1000)); mix = [p if r2.random() < fr else q for p, q in zip(POS, NEG)]
        R['power'][fr] = score(mix, f'mix f={fr:.2f} (K2 tokens in N- text)')
    R['gate'] = R['P+']['ratio'] >= 2 and abs(R['N-']['ratio']) < 2
    print('GATE:', 'PASS' if R['gate'] else 'FAIL')
else:
    d = json.load(open(slim)); fnum = lambda f: int(re.match(r'f(\d+)', f).group(1))
    def sect(pred):
        W = []
        for fol in sorted(d['pages'], key=fnum):
            if not pred(fol): continue
            for ln, rec in d['pages'][fol].items():
                t = rec.get('t', {}).get('ZLZB')
                if t: W += [w for w in re.split(r'[ .]+', t) if w and re.fullmatch(r'[a-z]+', w)]
        return W
    stars = sect(lambda f: 103 <= fnum(f) <= 116)
    pharma = sect(lambda f: fnum(f) in (88, 89, 99, 100, 101, 102))
    herbal = sect(lambda f: (1 <= fnum(f) <= 57 and f != 'f57v') or fnum(f) in (65, 66))
    R['stars'] = score(stars, 'PRIMARY  Stars/recipes f103-f116')
    R['pharma'] = score(pharma, 'SECONDARY pharmaceutical f88-89,f99-102')
    R['herbal_fitted'] = score(herbal, 'descriptive: herbal (fitted, not evidence)')
pickle.dump(R, open(outp, 'wb'))
