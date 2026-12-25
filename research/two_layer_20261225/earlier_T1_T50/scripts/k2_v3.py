"""Instrument V3: reading coverage adjusted for code-image size. Usage: python3 -I k2_v3.py KEYDIR LAT.pkl GEORG.md SLIM.json PHASE OUT.pkl"""
import sys, os, re, json, random, copy, pickle, collections, statistics as st
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import k2_engine as E
from latin_norm import norm
keydir, latp, gmd, slim, phase, outp = sys.argv[1:7]
K = E.load(keydir); vocab = collections.Counter(pickle.load(open(latp, 'rb')))
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'k2_seq.py')).read()
g = {'K': K, 'vocab': vocab, 'E': E, 'copy': copy, 'collections': collections, 'gmd': gmd, 're': re, 'norm': norm}
exec(src.split("rng = random.Random(SEED)")[0].split("# ---- band null (same as k2_test) ----")[1], g)
exec("def georg_nonherbal():" + src.split("def georg_nonherbal():")[1].split("R = {}")[0], g)
rng = random.Random(20261221); NULLK = [g['band_shuffle'](K, rng) for _ in range(100)]
IDX_T = E.build_index(vocab, K); IDX_N = [E.build_index(vocab, k) for k in NULLK]
SZ_T = len(IDX_T); SZ_N = [len(i) for i in IDX_N]
def cov(tokens, Kx, idx): return sum(1 for v, c in E.decrypt(tokens, Kx, idx) if c) / len(tokens)
def score(tokens, label):
    o = cov(tokens, K, IDX_T); n = [cov(tokens, k, i) for k, i in zip(NULLK, IDX_N)]
    mx, my = st.mean(SZ_N), st.mean(n)
    b = sum((x - mx) * (y - my) for x, y in zip(SZ_N, n)) / sum((x - mx) ** 2 for x in SZ_N); a = my - b * mx
    res = [y - (a + b * x) for x, y in zip(SZ_N, n)]; sd = st.pstdev(res)
    eff = o - (a + b * SZ_T); ratio = eff / sd; tail = (1 + sum(r >= eff for r in res)) / (1 + len(res))
    print(f"{label:44s} N={len(tokens):6d}  cov {o:.4f}  pred {a+b*SZ_T:.4f}  slope/100codes {b*100:+.4f}  resid SD {sd:.4f}  effect {eff:+.4f}  ratio {ratio:6.2f}  tail {tail:.3f}", flush=True)
    return dict(label=label, obs=o, pred=a + b * SZ_T, sd=sd, effect=eff, ratio=ratio, tail=tail, slope=b)
R = {}; ws = g['georg_nonherbal']()
for tag, (a0, b0, seed) in {'pair1': (0, 10000, 7), 'pair2': (40000, 50000, 8)}.items():
    lat = ws[a0:b0]; POS = E.encrypt(lat, K); NEG = E.encrypt(lat, g['full_shuffle'](K, random.Random(seed)))
    n = min(len(POS), len(NEG)); POS, NEG = POS[:n], NEG[:n]
    R[tag] = {'P+': score(POS, f'{tag} P+ right-key'), 'N-': score(NEG, f'{tag} N- wrong-key seed {seed}')}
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
