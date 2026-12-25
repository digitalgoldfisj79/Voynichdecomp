"""BUNDLE test, Phase 1 (VMS herbal SEALED). Ed's model: 104 concepts -> glyph pieces; a vord combines concept pieces.
Prediction 3: pieces inside a vord co-occur the way categories co-occur in remedies.
Units: GPT's three-field method (32 within-word pair merges; opening / joined middle / ending), merges learned ONLY on
input/external.json = the non-herbal bathing+stars frequency table shipped in Herbal_slots_replay.
Statistic S: within-vord dependence between opening and ending = plug-in MI(O;E) minus mean MI under a position-preserving
shuffle (endings permuted among vords that have both fields); Z = excess / shuffle SD.
Streams (all known-answer, no VMS herbal text):
  - Timm-Schinner streams (Rozanova-Temerev shipped seeds 1-3): VMS-like word grammar, no concepts.
  - Remedy-bundle vords: Pseudo-Apuleius remedies (Herbal_bundles.csv, 419), two concept categories placed in opening/ending,
    concepts mapped to real non-herbal pieces of that position by a random key (one piece per concept).
  - Field-shuffled bundles: each category column permuted across remedies (concepts independent) -> the 'no bundle structure' arm.
  - Mixtures: bundle vords inserted into Timm filler at the concept share the capacity checks allow.
Usage: python3 -I s11_bundle_phase1.py OUTPKL"""
import sys, os, json, csv, random, pickle, itertools, collections
import numpy as np
OUT = sys.argv[1]
EXT = 'dl_gpt/slots/input/external.json'; BUND = 'src/Herbal_bundles.csv'
TIMM = 'ext2/voynich-units/data/controls/selfcitation/selfcite_seed{}.txt'
HERBAL_TOKENS = 10382
# ---- learned split (re-implemented from the description and features.py logic; not GPT's code executed) ----
def apply(w, steps):
    a = tuple(w)
    for x, y in steps:
        out, i = [], 0
        while i < len(a):
            if i + 1 < len(a) and a[i] == x and a[i + 1] == y: out.append(x + y); i += 2
            else: out.append(a[i]); i += 1
        a = tuple(out)
    return a
def learn(freq, n=32):
    a = {w: tuple(w) for w in freq}; steps = []
    for _ in range(n):
        pairs = collections.Counter()
        for w, v in a.items():
            for p in zip(v, v[1:]): pairs[p] += freq[w]
        pair = min(pairs, key=lambda q: (-pairs[q], q)); steps.append(pair)
        a = {w: apply(v, [pair]) for w, v in a.items()}
    return steps
def fields(w, steps):
    v = apply(w, steps)
    return (v[0], ''.join(v[1:-1]), v[-1] if len(v) > 1 else '')
freq = json.load(open(EXT)); STEPS = learn(freq)
INV = {0: collections.Counter(), 2: collections.Counter()}
for w, c in freq.items():
    o, m, e = fields(w, STEPS); INV[0][o] += c
    if e: INV[2][e] += c
# ---- statistic ----
def mi(a, b):
    n = len(a); J = collections.Counter(zip(a, b)); A = collections.Counter(a); B = collections.Counter(b)
    return sum(c / n * np.log2(c * n / (A[x] * B[y])) for (x, y), c in J.items())
def S(vords, R=200, rng=None):
    rng = rng or random.Random(0)
    pairs = [(o, e) for o, m, e in vords if o and e]
    O = [p[0] for p in pairs]; E = [p[1] for p in pairs]
    m0 = mi(O, E); sh = []
    for _ in range(R):
        Es = E[:]; rng.shuffle(Es); sh.append(mi(O, Es))
    mu, sd = float(np.mean(sh)), float(np.std(sh, ddof=1))
    return dict(n=len(pairs), mi=m0, mu=mu, sd=sd, excess=m0 - mu, Z=(m0 - mu) / sd)
# ---- streams ----
def timm_vords(seed, n=HERBAL_TOKENS):
    toks = [w for l in open(TIMM.format(seed)) for w in l.split()][:n]
    return [fields(w, STEPS) for w in toks]
sp = lambda s: [x.strip() for x in s.split('|') if x.strip()]
REM = list(csv.DictReader(open(BUND, encoding='utf-8-sig')))
CATS = {'topic': 'topics', 'material': 'material', 'prep': 'preparation', 'admin': 'administration_104'}
def bundle_pairs(ca, cb, shuffle_fields=False, rng=None):
    A = [sp(r[CATS[ca]]) for r in REM]; B = [sp(r[CATS[cb]]) for r in REM]
    if shuffle_fields:
        A = A[:]; B = B[:]; rng.shuffle(A); rng.shuffle(B)
    return [(a[0], b[0]) for a, b in zip(A, B) if a and b]
def key_for(concepts, pos, rng):
    pieces = list(INV[pos]); w = np.array([INV[pos][p] for p in pieces], float); w /= w.sum()
    choice = np.random.default_rng(rng.randrange(1 << 30)).choice(len(pieces), size=len(concepts), replace=len(concepts) > len(pieces), p=w)   # more concepts than pieces -> collisions
    return {c: pieces[i] for c, i in zip(sorted(concepts), choice)}
def encode(pairs, rng):
    ka = key_for({a for a, _ in pairs}, 0, rng); kb = key_for({b for _, b in pairs}, 2, rng)
    return [(ka[a], '', kb[b]) for a, b in pairs]
def mixture(bvords, share, rng, seed):
    filler = timm_vords(seed)
    nb = int(round(share * HERBAL_TOKENS)); reps = max(1, -(-nb // len(bvords)))
    b = (bvords * reps)[:nb] if share < 1 else bvords
    f = filler[:HERBAL_TOKENS - len(b)] if share < 1 else []
    out = b + f; rng.shuffle(out); return out
def main():
    rng = random.Random(20261240); res = dict(steps=STEPS, inv_sizes={k: len(v) for k, v in INV.items()})
    print('learned merges (non-herbal):', ' '.join(x + '+' + y for x, y in STEPS[:16]), '...')
    print('piece inventory: openings', len(INV[0]), 'endings', len(INV[2]))
    res['timm'] = {s: S(timm_vords(s), rng=rng) for s in (1, 2, 3)}
    for s, r in res['timm'].items(): print(f"Timm seed {s}: n {r['n']}  MI {r['mi']:.3f}  shuffle {r['mu']:.3f}±{r['sd']:.4f}  excess {r['excess']:.3f}  Z {r['Z']:.1f}")
    # pure bundles: every ordered category pair, real vs field-shuffled (30 keys each)
    res['pure'] = {}
    for ca, cb in itertools.permutations(CATS, 2):
        real = [S(encode(bundle_pairs(ca, cb), rng), R=100, rng=rng)['excess'] for _ in range(30)]
        shuf = [S(encode(bundle_pairs(ca, cb, True, rng), rng), R=100, rng=rng)['excess'] for _ in range(30)]
        d = (np.mean(real) - np.mean(shuf)) / np.sqrt((np.var(real, ddof=1) + np.var(shuf, ddof=1)) / 2)
        n = len(bundle_pairs(ca, cb))
        res['pure'][(ca, cb)] = dict(n=n, real=real, shuf=shuf, sep=float(d))
        print(f'pure {ca:8s}->{cb:8s} n {n:3d}  excess real {np.mean(real):.3f}  shuffled {np.mean(shuf):.3f}  separation {d:.2f} SD')
    best = max(res['pure'], key=lambda k: res['pure'][k]['sep']); res['best'] = best
    print('best-case layout:', best)
    # mixtures at concept shares: each remedy once (~natural), dictionary capacity (12.4%), verse capacity (48.5%)
    res['mix'] = {}
    for share in (len(bundle_pairs(*best)) / HERBAL_TOKENS, 0.124, 0.323, 0.485):
        real, shuf = [], []
        for i in range(30):
            sd = 1 + i % 3
            real.append(S(mixture(encode(bundle_pairs(*best), rng), share, rng, sd), R=100, rng=rng))
            shuf.append(S(mixture(encode(bundle_pairs(*best, True, rng), rng), share, rng, sd), R=100, rng=rng))
        er = [x['excess'] for x in real]; es = [x['excess'] for x in shuf]
        thr = np.percentile(es, 95); power = float(np.mean([x > thr for x in er]))
        d = (np.mean(er) - np.mean(es)) / np.sqrt((np.var(er, ddof=1) + np.var(es, ddof=1)) / 2)
        res['mix'][share] = dict(real=real, shuf=shuf, sep=float(d), power=power)
        print(f'mixture share {share:.3f}: excess real {np.mean(er):.4f}±{np.std(er):.4f}  shuffled {np.mean(es):.4f}±{np.std(es):.4f}  separation {d:.2f} SD  power(real>95th pct shuffled) {power:.2f}  median Z real {np.median([x["Z"] for x in real]):.1f}')
    pickle.dump(res, open(OUT, 'wb'))
if __name__ == '__main__':
    main()
