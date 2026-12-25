"""T8-B: what each consensus field follows (herbal A), with the self-citation generator parsed by the same field lists as yardstick.
Information (bits) between a field's filler and: place in the line; the page; the same field of the vord before it in the line; the
ending field of the vord before it.  Excess over a shuffle that removes exactly that link; 200 shuffles.
Usage: python3 -I s57_follows.py OUTJSON"""
import sys, json, math, pickle, collections, importlib.util, re
import numpy as np
OUT = sys.argv[1]; sys.argv = [sys.argv[0], 'none', '/dev/null', '400']
spec = importlib.util.spec_from_file_location('L', 'scripts/s26_order_ladder.py'); L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
UNIT = re.compile(r'c[ktpf]h|ch|sh|[a-z]'); U = lambda w: tuple(UNIT.findall(w)); PK = pickle.load(open('work/s56_parse_vms.pkl', 'rb')); K, LISTS = PK['K'], PK['lists']
FIELDS = [s for s in range(K) if LISTS[s].get((), 0) < 0.99]; NAMES = {0: 'opener', 1: 'gallows', 3: 'bench / ch', 4: 'ending block'}; _memo = {}
def parse(w):
    if w in _memo: return _memo[w]
    n = len(w); NEG = -1e18; best = [[NEG] * (K + 1) for _ in range(n + 1)]; back = {}; best[0][0] = 0.0
    for s in range(K):
        for i in range(n + 1):
            if best[i][s] == NEG: continue
            for j in range(i, n + 1):
                p = LISTS[s].get(w[i:j])
                if p:
                    v = best[i][s] + math.log(p)
                    if v > best[j][s + 1]: best[j][s + 1] = v; back[(j, s + 1)] = i
    out = None
    if best[n][K] != NEG:
        out, j = [], n
        for s in range(K, 0, -1): i = back[(j, s)]; out.append(w[i:j]); j = i
        out = out[::-1]
    _memo[w] = out; return out
def arrays(pages):
    rows, ids = [], [dict() for _ in range(K)]; tot = ok = 0
    for pi, p in enumerate(pages):
        for ln in p:
            n = len(ln); prev = -1
            for j, w in enumerate(ln):
                tot += 1; f = None if w.startswith('?') else parse(U(w))
                if f is None: prev = -1; continue
                ok += 1; rows.append([pi, 3 if n == 1 else 0 if j == 0 else 1 if j == n - 1 else 2, prev] + [ids[s].setdefault(f[s], len(ids[s])) for s in range(K)]); prev = len(rows) - 1
    A = np.array(rows, dtype=np.int64); return dict(page=A[:, 0], place=A[:, 1], prev=A[:, 2], X=A[:, 3:], coverage=ok / tot)
def mi(a, b):
    n = len(a); H = lambda v: -float((v / n * np.log2(v / n)).sum()); c = lambda x: np.unique(x, return_counts=True)[1]
    return H(c(a)) + H(c(b)) - H(c(a * (int(b.max()) + 1) + b))
def within(x, g, rng):
    o1 = np.lexsort((np.arange(len(x)), g)); o2 = np.lexsort((rng.random(len(x)), g)); y = np.empty_like(x); y[o1] = x[o2]; return y
def table(D, seed, B=200):
    rng = np.random.default_rng(seed); page, place, prev, X = D['page'], D['place'], D['prev'], D['X']; idx = np.where(prev >= 0)[0]; pi = prev[idx]; gp = page * 4 + place; E = X[:, FIELDS[-1]]; out = {}
    for s in FIELDS:
        x = X[:, s]; cells = {'place in line': (mi(x, place), [mi(within(x, page, rng), place) for _ in range(B)]), 'page': (mi(x, page), [mi(rng.permutation(x), page) for _ in range(B)])}
        nn, cn = [], []
        for _ in range(B): y = within(x, gp, rng); nn.append(mi(y[idx], y[pi])); cn.append(mi(y[idx], E[pi]))
        cells['same field of the vord before'] = (mi(x[idx], x[pi]), nn)
        if s != FIELDS[-1]: cells['ending of the vord before'] = (mi(x[idx], E[pi]), cn)
        out[NAMES[s]] = {k: dict(bits=round(r, 4), excess=round(r - float(np.mean(nl)), 4), z=round((r - float(np.mean(nl))) / float(np.std(nl, ddof=1)), 1)) for k, (r, nl) in cells.items()}
    return out
def shuffled(D, rng, scope):
    g = D['page'] if scope == 'page' else np.zeros(len(D['page']), dtype=np.int64); o1 = np.lexsort((np.arange(len(g)), g)); o2 = np.lexsort((rng.random(len(g)), g)); X = np.empty_like(D['X']); X[o1] = D['X'][o2]; return dict(D, X=X)
V = arrays(L.vms_pages(L.sections()['herbal A'])); rng = np.random.default_rng(20268500); res = dict(coverage_vms=round(V['coverage'], 3), fields=[NAMES[s] for s in FIELDS])
g1 = table(shuffled(V, rng, 'page'), 20268501); g2 = table(shuffled(V, rng, 'all'), 20268502)
res['gate'] = dict(within_page_max_z=max(c['z'] for f in g1.values() for k, c in f.items() if k != 'page'), across_pages_max_z=max(f['page']['z'] for f in g2.values())); print('gate:', res['gate'], flush=True)
res['vms'] = table(V, 20268510); G = []
for k in (1, 2, 3, 4, 5):
    pg, bad = L.ts_pages(f'work/timm_herbal/herbal_selfcite_seed{k}.txt', True); D = arrays(pg); G.append(table(D, 20268520 + k)); res.setdefault('coverage_generator', []).append(round(D['coverage'], 3))
res['generator'] = {f: {k: dict(mean=round(float(np.mean([g[f][k]['excess'] for g in G])), 4), sd=round(float(np.std([g[f][k]['excess'] for g in G], ddof=1)), 4)) for k in res['vms'][f]} for f in res['vms']}
print('coverage: manuscript', res['coverage_vms'], 'generator', res['coverage_generator'])
for f in res['vms']:
    for k, c in res['vms'][f].items():
        g = res['generator'][f][k]; fol = c['excess'] >= 0.01 and c['z'] >= 4; more = fol and c['excess'] - g['mean'] >= 2 * g['sd'] and c['excess'] >= 1.5 * g['mean']; c['follows'] = bool(fol); c['more_than_generator'] = bool(more)
        print(f"  {f:13s} | {k:30s} | manuscript {c['excess']:+.4f} bits z {c['z']:+6.1f} {'FOLLOWS' if fol else '       '} | generator {g['mean']:+.4f} (SD {g['sd']:.4f}) {'MORE' if more else ''}")
json.dump(res, open(OUT, 'w'), indent=1)
