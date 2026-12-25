"""T25: quick checks on a Notation Four build that the frozen scorecard does not carry: sheet likeness of first and last glyphs (the T24 count), mean length, two-ticket shares.
Usage: python3 -I s143_four_eval.py BUILDPKL [NPERM]"""
import sys, re, json, pickle, collections, numpy as np
UNIT = re.compile(r'c[ktpf]h|ch|sh|[a-z]'); U = lambda w: UNIT.findall(w); B = pickle.load(open(sys.argv[1], 'rb')); NPERM = int(sys.argv[2]) if len(sys.argv) > 2 else 500
slim = json.load(open('ext/Voynichdecomp/voynich_transcriptions_slim.json'))['pages'] if False else None
names = pickle.load(open('work/T25_names.pkl', 'rb'))
def where(name):
    n = int(re.match(r'f(\d+)', name).group(1))
    if n <= 56: q = (n - 1) // 8; sh = min(n - 8 * q - 1, 8 * q + 8 - n)
    else: q = 7; sh = {57: 0, 66: 0, 58: 1, 65: 1}[n]
    return dict(leaf=n, quire=q, sheet=(q, sh))
def test(pages, pick, rg, nperm):
    W = [where(f) for f, _ in pages]; NP = len(pages); rows = [(i, pick(w), 0 if j == 0 else 2 if j == len(ln) - 1 else 1) for i, (_, lines) in enumerate(pages) for ln in lines for j, w in enumerate(ln)]
    c = collections.Counter(g for _, g, _ in rows); keep = [g for g, v in c.items() if v >= 0.01 * len(rows)]; gi = {g: k for k, g in enumerate(keep)}; K = len(keep) + 1; O = np.zeros((NP, K)); E = np.zeros((NP, K)); rate = np.zeros((3, K))
    for i, g, p in rows: rate[p, gi.get(g, K - 1)] += 1
    rate /= np.maximum(rate.sum(1, keepdims=True), 1)
    for i, g, p in rows: O[i, gi.get(g, K - 1)] += 1; E[i] += rate[p]
    Z = (O - E) / np.sqrt(E + 0.5); Z /= np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-9); T = collections.defaultdict(list)
    for i in range(NP):
        for j in range(i + 1, NP):
            a, b = W[i], W[j]
            if a['quire'] == b['quire']: T['leaf' if a['leaf'] == b['leaf'] else 'sheet' if a['sheet'] == b['sheet'] else 'other'].append((i, j))
    I = {k: np.array(v) for k, v in T.items()}
    def st(Zn): Sm = Zn @ Zn.T; m = {k: float(Sm[I[k][:, 0], I[k][:, 1]].mean()) for k in I}; return m['sheet'] - m['other']
    r2 = st(Z); QI = [np.array([i for i in range(NP) if W[i]['quire'] == q], dtype=int) for q in range(8)]; n2 = []
    for _ in range(nperm):
        p = np.arange(NP)
        for qi in QI: p[qi] = rg.permutation(qi)
        n2.append(st(Z[p]))
    return round(r2, 3), round((r2 - float(np.mean(n2))) / float(np.std(n2, ddof=1)), 1)
pg = [(f, [ln['vords'] for ln in b['lines']]) for f, b in zip(names, B['BUILT'])]; rg = np.random.default_rng(1); toks = [w for _, ls in pg for l in ls for w in l]; tot = B['readback'][1]; ws = B['writer_stat']
res = dict(sheet_first=test(pg, lambda w: U(w)[0], rg, NPERM), sheet_last=test(pg, lambda w: U(w)[-1], rg, NPERM), mean_units=round(sum(len(U(w)) for w in toks) / len(toks), 2), shared=round(ws.get('shared mark', 0) / tot, 3), own=round(ws.get('own marks', 0) / tot, 3), bits=[round(x, 2) for x in B['bits']], vords=len(toks), readback=B['readback'])
print(json.dumps(res)); json.dump(res, open(sys.argv[1].replace('.pkl', '_eval.json'), 'w'))
