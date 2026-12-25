"""T4 bounding run: the record statistics of s35 with the line's type added to the shuffle strata, plus a descriptive list of
the pairs with the largest excess.   Usage: python3 -I s37_record_bound.py OUTJSONL"""
import sys, re, json, importlib.util, collections
import numpy as np
from rapidfuzz import process
from rapidfuzz.distance import Levenshtein
OUT = sys.argv[1]; sys.argv = [sys.argv[0], 'none', '/dev/null', '2000']
spec = importlib.util.spec_from_file_location('R2', 'scripts/s35_record2.py'); R2 = importlib.util.module_from_spec(spec); spec.loader.exec_module(R2)
S, L = R2.S, R2.L; seg_crib = S.seg_crib; STATS = R2.STATS
def pages_with_types(pred):
    out, k = [], 0
    for f, Ls in L.slim()['pages'].items():
        if not pred(f): continue
        page = []
        for r in Ls.values():
            t = (r.get('t') or {}).get('ZLZB')
            if not t: continue
            a = (r.get('s') or {}).get('ZLZB'); u = r.get('u') or ''; line = []
            for w in re.split(r'[ .]+', a or t):
                if not w: continue
                if re.fullmatch(r'[a-z]+', w): line.append(w)
                else: k += 1; line.append(f'?{k}?')
            if line: page.append((line, 0 if u[1:2] == 'P' and u[:1] == '@' else 1 if u[1:2] == 'P' else 2))
        if page: out.append(page)
    return out
def measure_x(pagesT, ndraw=2000, seed=0, nE=150, top=0):
    toks, pg, pos, lens, lt = [], [], [], [], []
    for pi, p in enumerate(pagesT):
        for Ln, ty in p:
            n = len(Ln); lens.append(n)
            for j, w in enumerate(Ln): toks.append(w); pg.append(pi); pos.append(3 if n == 1 else 0 if j == 0 else 1 if j == n - 1 else 2); lt.append(ty)
    types = sorted(set(toks)); tid = {w: i for i, w in enumerate(types)}; T = len(types)
    tok = np.array([tid[w] for w in toks], dtype=np.int64); pg = np.array(pg, dtype=np.int64); pos = np.array(pos, dtype=np.int64); lt = np.array(lt, dtype=np.int64); NP = int(pg.max()) + 1
    ph = np.array([w.startswith('?') for w in types])
    D = process.cdist(types, types, scorer=Levenshtein.distance, score_cutoff=2, dtype=np.uint8, workers=2); near1, near2 = D <= 1, D <= 2
    def ids(f):
        m = {}; return np.array([m.setdefault(f(w), len(m)) for w in types], dtype=np.int64)
    f1, lpc = ids(L.first_unit), ids(lambda w: seg_crib(w)[-1]); stem = ids(lambda w: w if w.startswith('?') else L.RED['drop last piece'](w)); full = np.arange(T, dtype=np.int64)
    strat = (((pg * 3 + lt) * 4 + pos) * (int(f1.max()) + 1) + f1[tok]) * (int(lpc.max()) + 1) + lpc[tok]          # the only change: line type in the strata
    order1 = np.lexsort((np.arange(len(tok)), strat)); _, cnt = np.unique(strat, return_counts=True); movable = float(cnt[cnt > 1].sum()) / len(tok)
    PI, PJ, s = [], [], 0
    for n in lens:
        if n > 1:
            i, j = np.triu_indices(n, 1); PI.append(i + s); PJ.append(j + s)
        s += n
    PI = np.concatenate(PI); PJ = np.concatenate(PJ); PP = pg[PI]
    def counts(t):
        a, b = t[PI], t[PJ]; ok = ~(ph[a] | ph[b]); allp = ok & ~near1[a, b]; unr = ok & ~near2[a, b] & (f1[a] != f1[b]) & (lpc[a] != lpc[b]); out = []
        for lab in (full, stem):
            la, lb = lab[a], lab[b]; ne = la != lb; key = np.minimum(la, lb) * T + np.maximum(la, lb)
            for mask in (allp & ne, unr & ne):
                kp = np.unique(key[mask] * NP + PP[mask]); out.append(np.unique(kp // NP, return_counts=True))
        return out
    rng = np.random.default_rng(seed)
    def draw():
        order2 = np.lexsort((rng.random(len(tok)), strat)); t2 = np.empty_like(tok); t2[order1] = tok[order2]; return t2
    bank = [counts(draw()) for _ in range(nE)]; KE = []
    for c in range(4):
        K, inv = np.unique(np.concatenate([b[c][0] for b in bank]), return_inverse=True); E = np.zeros(len(K)); np.add.at(E, inv, np.concatenate([b[c][1] for b in bank])); E /= nE
        KE.append((K, E, float((E * E / (E + 0.5)).sum())))
    def stats(t):
        out = []
        for c, (k, m) in enumerate(counts(t)):
            K, E, SE = KE[c]; Q = float((m * (m - 1) / 2).sum()); j = np.searchsorted(K, k); j[j >= len(K)] = 0; e = np.where(K[j] == k, E[j], 0.0)
            out += [Q, SE + float(((m - e) ** 2 / (e + 0.5) - e * e / (e + 0.5)).sum())]
        return out
    real = np.array(stats(tok)); nulls = np.array([stats(draw()) for _ in range(ndraw)])
    mean, sd = nulls.mean(0), nulls.std(0, ddof=1); z = (real - mean) / np.where(sd > 0, sd, np.inf); zn = (nulls - mean) / np.where(sd > 0, sd, np.inf)
    res = dict(tokens=len(tok), movable=round(movable, 3), real=np.round(real, 2).tolist(), mean=np.round(mean, 2).tolist(), sd=np.round(sd, 2).tolist(), z=np.round(z, 2).tolist(),
               maxz=round(float(z.max()), 2), best=list(STATS[int(np.argmax(z))]), fw_p=(1 + int((zn.max(1) >= z.max()).sum())) / (ndraw + 1))
    if top:
        k, m = counts(tok)[0]; K, E, SE = KE[0]; j = np.searchsorted(K, k); j[j >= len(K)] = 0; e = np.where(K[j] == k, E[j], 0.0); o = np.argsort(-(m - e))[:top]
        res['top_pairs'] = [(types[int(k[i] // T)], types[int(k[i] % T)], int(m[i]), round(float(e[i]), 2)) for i in o]
        res['q_share_top'] = round(float((m[o] * (m[o] - 1) / 2).sum() / max((m * (m - 1) / 2).sum(), 1)), 3)
    return res
if __name__ == '__main__':
    with open(OUT, 'w') as fh:
        for i, (name, pred) in enumerate(L.sections().items()):
            P = pages_with_types(pred); r = measure_x(P, seed=20263900 + i, top=15 if name == 'bathing' else 0); r['name'] = name
            r['line_types'] = dict(collections.Counter(ty for p in P for _, ty in p)); fh.write(json.dumps(r) + '\n'); fh.flush()
            print(f"{name:9s} tok {r['tokens']} mov {r['movable']:.2f} line types {r['line_types']} | z " + ' '.join(f"{x:+.1f}" for x in r['z']) + f" | max z{r['maxz']:+.1f} {' / '.join(r['best'])} fw p {r['fw_p']:.4f}", flush=True)
            if 'top_pairs' in r: print('   largest-excess pairs (vord, vord, pages sharing a line, expected):', r['top_pairs'])
