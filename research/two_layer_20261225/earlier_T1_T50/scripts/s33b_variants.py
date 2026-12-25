"""T4 RECORD test, Phase 1 variant exploration (known-answer texts only; the manuscript is not read).
For each text and null: z of R, Q = sum C(m,2), and X2 = sum (m - E)^2 / (E + 0.5) with E from a separate bank of null draws,
on all dissimilar pairs and on form-unrelated pairs, full vord only.   Usage: python3 -I s33b_variants.py OUTJSONL"""
import sys, json, random, pickle, collections, importlib.util
import numpy as np
from rapidfuzz import process
from rapidfuzz.distance import Levenshtein
OUT = sys.argv[1]; sys.argv = [sys.argv[0], 'none', '/dev/null', '400']
spec = importlib.util.spec_from_file_location('S', 'scripts/s33_record.py'); S = importlib.util.module_from_spec(spec); spec.loader.exec_module(S)
L = S.L; seg_crib = S.seg_crib
def explore(pages, null, nE=150, ndraw=300, seed=0):
    toks, pg, pos, lens = [], [], [], []
    for pi, p in enumerate(pages):
        for Ln in p:
            n = len(Ln); lens.append(n)
            for j, w in enumerate(Ln): toks.append(w); pg.append(pi); pos.append(3 if n == 1 else 0 if j == 0 else 1 if j == n - 1 else 2)
    types = sorted(set(toks)); tid = {w: i for i, w in enumerate(types)}; T = len(types)
    tok = np.array([tid[w] for w in toks], dtype=np.int64); pg = np.array(pg, dtype=np.int64); pos = np.array(pos, dtype=np.int64); NP = int(pg.max()) + 1
    near = process.cdist(types, types, scorer=Levenshtein.distance, score_cutoff=1, dtype=np.uint8, workers=2) <= 1
    def ids(f):
        m = {}; return np.array([m.setdefault(f(w), len(m)) for w in types], dtype=np.int64)
    f1, lpc, lun = ids(L.first_unit), ids(lambda w: seg_crib(w)[-1]), ids(L.last_unit); lastkey = lpc if null == 'piece' else lun
    strat = ((pg * 4 + pos) * (int(f1.max()) + 1) + f1[tok]) * (int(lastkey.max()) + 1) + lastkey[tok]; order1 = np.lexsort((np.arange(len(tok)), strat))
    PI, PJ, s = [], [], 0
    for n in lens:
        if n > 1:
            i, j = np.triu_indices(n, 1); PI.append(i + s); PJ.append(j + s)
        s += n
    PI = np.concatenate(PI); PJ = np.concatenate(PJ); PP = pg[PI]
    def counts(t, unrel):
        a, b = t[PI], t[PJ]; mask = ~near[a, b] & (a != b)
        if unrel: mask &= (f1[a] != f1[b]) & (lpc[a] != lpc[b])
        key = (np.minimum(a, b) * T + np.maximum(a, b))[mask]; kp = np.unique(key * NP + PP[mask]); kk = kp // NP
        return np.unique(kk, return_counts=True)
    rng = np.random.default_rng(seed)
    def draw():
        order2 = np.lexsort((rng.random(len(tok)), strat)); t2 = np.empty_like(tok); t2[order1] = tok[order2]; return t2
    out = {}
    for unrel in (False, True):
        ks, ms = [], []
        for _ in range(nE):
            k, m = counts(draw(), unrel); ks.append(k); ms.append(m)
        K, inv = np.unique(np.concatenate(ks), return_inverse=True); E = np.zeros(len(K)); np.add.at(E, inv, np.concatenate(ms)); E /= nE; SE = float((E * E / (E + 0.5)).sum())
        def three(t):
            k, m = counts(t, unrel); R = float((m - 1).sum()); Q = float((m * (m - 1) / 2).sum())
            j = np.searchsorted(K, k); j[j >= len(K)] = 0; hit = K[j] == k; e = np.where(hit, E[j], 0.0)
            X = SE + float(((m - e) ** 2 / (e + 0.5) - e * e / (e + 0.5)).sum()); return R, Q, X
        real = np.array(three(tok)); nl = np.array([three(draw()) for _ in range(ndraw)]); z = (real - nl.mean(0)) / nl.std(0, ddof=1)
        p = (1 + (nl >= real).sum(0)) / (ndraw + 1)
        for i, nm in enumerate(('R', 'Q', 'X2')): out[nm + ('u' if unrel else '')] = (round(float(z[i]), 2), round(float(p[i]), 4), round(float(real[i] / nl.mean(0)[i]), 3))
    return out
if __name__ == '__main__':
    forms = L.chain_forms(12000, 20263301); rng = random.Random(20263302); reg = S.register_lines(); A = reg[:len(reg) // 2]
    voc = S.ts_types('work/timm_herbal/herbal_selfcite_seed1.txt'); T = []
    T.append(('POS', 'register A, arbitrary code', S.code_pages(S.paginate(A), forms)))
    T.append(('POS', 'register A, graded code', S.rank_pages(S.paginate(A), voc, forms)))
    r1 = S.remedy_pages('text', 1, rng); r1f = S.remedy_pages('free', 1, rng); r3f = S.remedy_pages('free', 3, rng); r2f = S.remedy_pages('free', 2, rng)
    for nm, rp in (('remedies 1 per line, text order', r1), ('remedies 1 per line, order-free', r1f), ('remedies 2 per line, order-free', r2f), ('remedies 3 per line, order-free', r3f)):
        T.append(('POS', nm + ', arbitrary code', S.code_pages(rp, forms))); T.append(('POS', nm + ', graded code', S.rank_pages(rp, voc, forms)))
    T.append(('NEG', 'register A graded, shuffled in page', S.shuffle_pages(S.rank_pages(S.paginate(A), voc, forms), rng)))
    T.append(('NEG', 'remedies 1 per line graded, shuffled in page', S.shuffle_pages(S.rank_pages(r1f, voc, forms), rng)))
    T.append(('NEG', 'remedies 3 per line graded, shuffled in page', S.shuffle_pages(S.rank_pages(r3f, voc, forms), rng)))
    gen = {}
    for k in (1, 2, 3, 4):
        gen[k], bad = L.ts_pages(f'work/timm_herbal/herbal_selfcite_seed{k}.txt', True); T.append(('NEG', f'generator herbal-tuned s{k}', gen[k]))
    tm = L.template(); NT = sum(map(sum, tm))
    for k in (2, 3):
        p, bad = L.ts_pages(f'ext2/voynich-units/data/controls/selfcitation/selfcite_seed{k}.txt', False)
        for bi, blk in enumerate(L.blocks(p, NT)[:2]): T.append(('NEG', f'generator whole-MS s{k} block {bi + 1}', blk))
    T.append(('NEG', 'ending-coherent lines (generator s1)', S.coherent(gen[1], rng)))
    with open(OUT, 'w') as fh:
        for k, (cls, name, pages) in enumerate(T):
            for null in ('piece', 'edge'):
                r = explore(pages, null, seed=20263500 + k); fh.write(json.dumps(dict(cls=cls, name=name, null=null, **{a: list(b) for a, b in r.items()})) + '\n'); fh.flush()
                print(f"{cls:4s} {name:52s} [{null:5s}] " + ' | '.join(f"{a} z{b[0]:+5.1f} p{b[1]:.3f}" for a, b in r.items()), flush=True)
