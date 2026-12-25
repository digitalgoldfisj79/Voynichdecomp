"""T24: the sheet result with no reading rule.  First and last glyph unit of every vord; page profiles; likeness of pages on one leaf / one sheet against other sheets of the quire.
Usage: python3 -I s140_sheet_replication.py"""
import sys, re, json, pickle, collections, importlib.util, numpy as np
sys.argv = ['x', 'none', '/dev/null', '400']; spec = importlib.util.spec_from_file_location('L', 'scripts/s26_order_ladder.py'); L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
UNIT = re.compile(r'c[ktpf]h|ch|sh|[a-z]'); U = lambda w: UNIT.findall(w); S = L.slim()['pages']; SEC = L.sections()
def where(name):
    mm = re.match(r'f(\d+)([rv])', name); n = int(mm.group(1))
    if n <= 56: q = (n - 1) // 8; sh = min(n - 8 * q - 1, 8 * q + 8 - n)
    elif n in (57, 58, 65, 66): q = 7; sh = {57: 0, 66: 0, 58: 1, 65: 1}[n]
    else: return None
    return dict(leaf=n, quire=q, sheet=(q, sh))
def ms_pages(pred, layer):
    out = []
    for f, Ls in S.items():
        if not pred(f) or where(f) is None: continue
        lines = []
        for r in Ls.values():
            t = (r.get('t') or {}).get(layer)
            if not t: continue
            ws = [w for w in re.split(r'[ .,]+', ((r.get('s') or {}).get(layer) or t)) if re.fullmatch(r'[a-z]+', w)]
            if ws: lines.append(ws)
        if sum(len(l) for l in lines) >= 20: out.append((f, lines))
    return out
def test(pages, pick, rg, nperm=2000):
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
    if any(k not in I or len(I[k]) < 3 for k in ('leaf', 'sheet', 'other')): return None
    def st(Zn): Sm = Zn @ Zn.T; m = {k: float(Sm[I[k][:, 0], I[k][:, 1]].mean()) for k in I}; return m['leaf'] - m['other'], m['sheet'] - m['other'], m
    r1, r2, m = st(Z); QI = [np.array([i for i in range(NP) if W[i]['quire'] == q], dtype=int) for q in range(8)]; QI = [x for x in QI if len(x)]; n1, n2 = [], []
    for _ in range(nperm):
        p = np.arange(NP)
        for qi in QI: p[qi] = rg.permutation(qi)
        a, b, _ = st(Z[p]); n1.append(a); n2.append(b)
    f = lambda r, nl: dict(effect=round(r, 4), null_sd=round(float(np.std(nl, ddof=1)), 4), z=round((r - float(np.mean(nl))) / float(np.std(nl, ddof=1)), 1), p=round((1 + sum(x >= r for x in nl)) / (nperm + 1), 4))
    return dict(pages=NP, vords=len(rows), pairs={k: len(v) for k, v in I.items()}, same_leaf=f(r1, n1), same_sheet=f(r2, n2), likeness={k: round(v, 3) for k, v in m.items()})
rg = np.random.default_rng(20262400); res = {}; first = lambda w: U(w)[0]; last = lambda w: U(w)[-1]; hA, hB = SEC['herbal A'], SEC['herbal B']
lay = collections.Counter(k for f, Ls in S.items() if hA(f) for r in Ls.values() for k in (r.get('t') or {})); print('layers on herbal A lines:', dict(lay)); second = next((k for k in ('TTLI', 'TTZB', 'H', 'GLLI', 'JSLI') if lay.get(k, 0) > 800), None); print('second transcriber used:', second)
def show(tag, r):
    res[tag] = r
    if r is None: print(f'{tag:58s} not enough pairs'); return
    print(f"{tag:58s} pages {r['pages']:3d} vords {r['vords']:5d} | same leaf {r['same_leaf']['effect']:+.3f} ({r['same_leaf']['z']:+.1f} SD) | same sheet {r['same_sheet']['effect']:+.3f} (null SD {r['same_sheet']['null_sd']:.3f}; {r['same_sheet']['z']:+.1f} SD) | likeness {r['likeness']}", flush=True)
for s_, nm in ((20261222, 0), (1, 1), (2, 2), (3, 3), (4, 4)):
    names = [f for f, _ in ms_pages(hA, 'ZLZB')]
    for kind, pk in (('Notation One (no sheet habit)', f'work/T19_build_late3_{nm}.pkl'), ('Notation Two (sheet habit in the start)', f'work/T22_build_n2flow_{nm}.pkl')):
        B = pickle.load(open(pk, 'rb')); allA = [f for f in S if hA(f)]; real_names = [f for f in allA]
        import itertools
        src_names = pickle.load(open('work/T19_build.pkl', 'rb')) and None
        pg = [(f, [ln['vords'] for ln in b['lines']]) for f, b in zip(B.get('NAMES') or [f for f in S if hA(f) and any((r.get('t') or {}).get('ZLZB') for r in S[f].values())], B['BUILT'])]
        for gl, pick in (('first glyph', first), ('last glyph', last)): show(f'KNOWN {kind}, draw {nm + 1}, {gl}', test(pg, pick, rg, 500))
for gl, pick in (('first glyph', first), ('last glyph', last)):
    show(f'(a) herbal A, ZL, {gl}', test(ms_pages(hA, 'ZLZB'), pick, rg))
    if second: show(f'(b) herbal A, {second}, {gl}', test(ms_pages(hA, second), pick, rg))
    show(f'(c) herbal B in quires 1 to 8, ZL, {gl}', test(ms_pages(hB, 'ZLZB'), pick, rg))
    show(f'(d) herbal A quires 1 to 3, ZL, {gl}', test([p for p in ms_pages(hA, 'ZLZB') if where(p[0])['quire'] <= 2], pick, rg)); show(f'(d) herbal A quires 4 to 8, ZL, {gl}', test([p for p in ms_pages(hA, 'ZLZB') if where(p[0])['quire'] >= 3], pick, rg))
json.dump(res, open('work/s140_replication.json', 'w'), indent=1)
