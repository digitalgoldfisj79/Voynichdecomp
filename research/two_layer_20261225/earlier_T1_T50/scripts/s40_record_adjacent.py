"""T4 fourth bounding step: the record statistics on SAME-LINE pairs and on NEIGHBOURING-LINE pairs (one vord from a line, one from
the next line of the same page). Full vord; Q and X2; all pairs and form-unrelated pairs; frozen strata (piece null).
Usage: python3 -I s40_record_adjacent.py OUTJSONL"""
import sys, re, json, random, importlib.util, collections
import numpy as np
from pathlib import Path
from rapidfuzz import process
from rapidfuzz.distance import Levenshtein
OUT = sys.argv[1]; sys.argv = [sys.argv[0], '/dev/null']
spec = importlib.util.spec_from_file_location('T3', 'scripts/s39_record_thirds.py')
src = open('scripts/s39_record_thirds.py').read().split("with open(OUT, 'w') as fh:")[0]          # reuse loaders without running its main block
ns = {'__name__': 'T3'}; sys.argv = [sys.argv[0], '/dev/null']; exec(compile(src, 's39_head', 'exec'), ns); B, L, zl3b_pages = ns['B'], ns['L'], ns['zl3b_pages']
R2, S = B.R2, B.S; seg_crib = S.seg_crib
def measure_pairs(pages, mode, ndraw=1000, seed=0, nE=150):
    toks, pg, pos, starts = [], [], [], []
    for pi, p in enumerate(pages):
        for Ln in p:
            n = len(Ln); starts.append((pi, len(toks), n))
            for j, w in enumerate(Ln): toks.append(w); pg.append(pi); pos.append(3 if n == 1 else 0 if j == 0 else 1 if j == n - 1 else 2)
    types = sorted(set(toks)); tid = {w: i for i, w in enumerate(types)}; T = len(types)
    tok = np.array([tid[w] for w in toks], dtype=np.int64); pg = np.array(pg, dtype=np.int64); pos = np.array(pos, dtype=np.int64); NP = int(pg.max()) + 1
    ph = np.array([w.startswith('?') for w in types])
    D = process.cdist(types, types, scorer=Levenshtein.distance, score_cutoff=2, dtype=np.uint8, workers=2); near1, near2 = D <= 1, D <= 2
    def ids(f):
        m = {}; return np.array([m.setdefault(f(w), len(m)) for w in types], dtype=np.int64)
    f1, lpc = ids(L.first_unit), ids(lambda w: seg_crib(w)[-1])
    strat = ((pg * 4 + pos) * (int(f1.max()) + 1) + f1[tok]) * (int(lpc.max()) + 1) + lpc[tok]; order1 = np.lexsort((np.arange(len(tok)), strat))
    PI, PJ = [], []
    if mode == 'same':
        for pi, s, n in starts:
            if n > 1:
                i, j = np.triu_indices(n, 1); PI.append(i + s); PJ.append(j + s)
    else:
        for (p1, s1, n1), (p2, s2, n2) in zip(starts, starts[1:]):
            if p1 == p2:
                i, j = np.meshgrid(np.arange(n1) + s1, np.arange(n2) + s2, indexing='ij'); PI.append(i.ravel()); PJ.append(j.ravel())
    PI = np.concatenate(PI); PJ = np.concatenate(PJ); PP = pg[PI]
    def counts(t):
        a, b = t[PI], t[PJ]; ok = ~(ph[a] | ph[b]) & (a != b); key = np.minimum(a, b) * T + np.maximum(a, b); out = []
        for mask in (ok & ~near1[a, b], ok & ~near2[a, b] & (f1[a] != f1[b]) & (lpc[a] != lpc[b])):
            kp = np.unique(key[mask] * NP + PP[mask]); out.append(np.unique(kp // NP, return_counts=True))
        return out
    rng = np.random.default_rng(seed)
    def draw():
        order2 = np.lexsort((rng.random(len(tok)), strat)); t2 = np.empty_like(tok); t2[order1] = tok[order2]; return t2
    bank = [counts(draw()) for _ in range(nE)]; KE = []
    for c in range(2):
        K, inv = np.unique(np.concatenate([b[c][0] for b in bank]), return_inverse=True); E = np.zeros(len(K)); np.add.at(E, inv, np.concatenate([b[c][1] for b in bank])); E /= nE
        KE.append((K, E, float((E * E / (E + 0.5)).sum())))
    def stats(t):
        out = []
        for c, (k, m) in enumerate(counts(t)):
            K, E, SE = KE[c]; j = np.searchsorted(K, k); j[j >= len(K)] = 0; e = np.where(K[j] == k, E[j], 0.0)
            out += [float((m * (m - 1) / 2).sum()), SE + float(((m - e) ** 2 / (e + 0.5) - e * e / (e + 0.5)).sum())]
        return out
    real = np.array(stats(tok)); nulls = np.array([stats(draw()) for _ in range(ndraw)]); mean, sd = nulls.mean(0), nulls.std(0, ddof=1)
    z = (real - mean) / sd; zn = (nulls - mean) / sd
    return dict(tokens=len(tok), pairs=int(len(PI)), real=np.round(real, 1).tolist(), mean=np.round(mean, 1).tolist(), sd=np.round(sd, 2).tolist(), z=np.round(z, 2).tolist(),
                maxz=round(float(z.max()), 2), fw_p=(1 + int((zn.max(1) >= z.max()).sum())) / (ndraw + 1))
if __name__ == '__main__':
    secs = L.sections(); Z = zl3b_pages(); zl = lambda name: [ls for f, ls in Z.items() if re.match(r'f\d+', f) and secs[name](f)]
    forms = L.chain_forms(12000, 20263501); reg = S.register_lines(); A = S.paginate(reg[:len(reg) // 2]); voc = S.ts_types('work/timm_herbal/herbal_selfcite_seed1.txt')
    tm = L.template(); NT = sum(map(sum, tm)); gp, bad = L.ts_pages('ext2/voynich-units/data/controls/selfcitation/selfcite_seed2.txt', False)
    jobs = [('known: register A, graded code', S.rank_pages(A, voc, forms)), ('known: generator whole-MS s2 block 4', L.blocks(gp, NT)[3]),
            ('bathing (slim)', L.vms_pages(secs['bathing'])), ('bathing (ZL3b)', zl('bathing')), ('herbal A (slim)', L.vms_pages(secs['herbal A'])), ('stars (slim)', L.vms_pages(secs['stars']))]
    with open(OUT, 'w') as fh:
        for i, (name, P) in enumerate(jobs):
            for mode in ('same', 'neighbour'):
                r = measure_pairs(P, 'same' if mode == 'same' else 'adj', seed=20264200 + i); r.update(name=name, mode=mode); fh.write(json.dumps(r) + '\n'); fh.flush()
                print(f"{name:38s} {mode:9s} pairs {r['pairs']:6d} | Q all {r['real'][0]:.0f}/{r['mean'][0]:.0f} z{r['z'][0]:+5.1f} | X2 all z{r['z'][1]:+5.1f} | Q unrelated z{r['z'][2]:+5.1f} | X2 unrelated z{r['z'][3]:+5.1f} | max z{r['maxz']:+5.1f} fw p {r['fw_p']:.4f}", flush=True)
