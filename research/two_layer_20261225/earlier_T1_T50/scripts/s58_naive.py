"""T8-C1: plain-character baseline for T8-B.  No parsing: every vord counted.
Features: first 1, first 2, last 1, last 2, last 3 EVA characters.  Same contexts, shuffles and gate as s57_follows.py.
Usage: python3 -I s58_naive.py OUTJSON"""
import sys, json, math, importlib.util
import numpy as np
OUT = sys.argv[1]; sys.argv = [sys.argv[0], 'none', '/dev/null', '400']
spec = importlib.util.spec_from_file_location('L', 'scripts/s26_order_ladder.py'); L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
FEATS = {'first 1': lambda w: w[:1], 'first 2': lambda w: w[:2], 'last 1': lambda w: w[-1:], 'last 2': lambda w: w[-2:], 'last 3': lambda w: w[-3:]}; NAMES = list(FEATS)
CROSS = [('first 1', 'last 1'), ('first 2', 'last 2'), ('first 2', 'last 3')]
def arrays(pages):
    rows, ids = [], [dict() for _ in NAMES]; tot = ok = 0
    for pi, p in enumerate(pages):
        for ln in p:
            n = len(ln); prev = -1
            for j, w in enumerate(ln):
                tot += 1
                if w.startswith('?') or not w: prev = -1; continue
                ok += 1; rows.append([pi, 3 if n == 1 else 0 if j == 0 else 1 if j == n - 1 else 2, prev] + [ids[s].setdefault(FEATS[nm](w), len(ids[s])) for s, nm in enumerate(NAMES)]); prev = len(rows) - 1
    A = np.array(rows, dtype=np.int64); return dict(page=A[:, 0], place=A[:, 1], prev=A[:, 2], X=A[:, 3:], coverage=ok / tot)
def ent(a): c = np.unique(a, return_counts=True)[1] / len(a); return -float((c * np.log2(c)).sum())
def mi(a, b): return ent(a) + ent(b) - ent(a * (int(b.max()) + 1) + b)
def within(x, g, rng):
    o1 = np.lexsort((np.arange(len(x)), g)); o2 = np.lexsort((rng.random(len(x)), g)); y = np.empty_like(x); y[o1] = x[o2]; return y
def table(D, seed, B=200):
    rng = np.random.default_rng(seed); page, place, prev, X = D['page'], D['place'], D['prev'], D['X']; idx = np.where(prev >= 0)[0]; pi = prev[idx]; gp = page * 4 + place; out = {}
    cell = lambda r, nl: dict(bits=round(r, 4), excess=round(r - float(np.mean(nl)), 4), z=round((r - float(np.mean(nl))) / float(np.std(nl, ddof=1)), 1))
    for s, nm in enumerate(NAMES):
        x = X[:, s]; c = {'place in line': cell(mi(x, place), [mi(within(x, page, rng), place) for _ in range(B)]), 'page': cell(mi(x, page), [mi(rng.permutation(x), page) for _ in range(B)])}
        nn = []
        for _ in range(B): y = within(x, gp, rng); nn.append(mi(y[idx], y[pi]))
        c['same feature of the vord before'] = cell(mi(x[idx], x[pi]), nn); c['entropy'] = round(ent(x), 3); out[nm] = c
    for a, b in CROSS:
        xa, xb = X[:, NAMES.index(a)], X[:, NAMES.index(b)]; nl = []
        for _ in range(B): y = within(xa, gp, rng); nl.append(mi(y[idx], xb[pi]))
        out[a][f'{b} of the vord before'] = cell(mi(xa[idx], xb[pi]), nl)
    return out
def shuffled(D, rng, scope):
    g = D['page'] if scope == 'page' else np.zeros(len(D['page']), dtype=np.int64); o1 = np.lexsort((np.arange(len(g)), g)); o2 = np.lexsort((rng.random(len(g)), g)); X = np.empty_like(D['X']); X[o1] = D['X'][o2]; return dict(D, X=X)
V = arrays(L.vms_pages(L.sections()['herbal A'])); rng = np.random.default_rng(20268600); res = dict(coverage_vms=round(V['coverage'], 3), tokens_vms=int(len(V['page'])))
g1 = table(shuffled(V, rng, 'page'), 20268601); g2 = table(shuffled(V, rng, 'all'), 20268602)
res['gate'] = dict(within_page_max_z=max(c['z'] for f in g1.values() for k, c in f.items() if k not in ('page', 'entropy')), across_pages_max_z=max(f['page']['z'] for f in g2.values())); print('gate:', res['gate'], flush=True)
res['vms'] = table(V, 20268610); G = []; res['coverage_generator'] = []; res['tokens_generator'] = []
for k in (1, 2, 3, 4, 5):
    pg, bad = L.ts_pages(f'work/timm_herbal/herbal_selfcite_seed{k}.txt', True); D = arrays(pg); G.append(table(D, 20268620 + k)); res['coverage_generator'].append(round(D['coverage'], 3)); res['tokens_generator'].append(int(len(D['page'])))
res['generator'] = {f: {k: (dict(mean=round(float(np.mean([g[f][k]['excess'] for g in G])), 4), sd=round(float(np.std([g[f][k]['excess'] for g in G], ddof=1)), 4)) if k != 'entropy' else round(float(np.mean([g[f][k] for g in G])), 3)) for k in res['vms'][f]} for f in res['vms']}
print('tokens: manuscript', res['tokens_vms'], 'generator', res['tokens_generator'], '| coverage', res['coverage_vms'], res['coverage_generator'])
for f in res['vms']:
    print(f"{f}: entropy manuscript {res['vms'][f]['entropy']} bits, generator {res['generator'][f]['entropy']}")
    for k, c in res['vms'][f].items():
        if k == 'entropy': continue
        g = res['generator'][f][k]; more = c['excess'] - g['mean'] >= 2 * g['sd'] and c['excess'] >= 1.5 * g['mean']; less = g['mean'] - c['excess'] >= 2 * g['sd'] and g['mean'] >= 1.5 * c['excess']; c['more_than_generator'] = bool(more); c['less_than_generator'] = bool(less)
        print(f"    {k:32s} | manuscript {c['excess']:+.4f} bits z {c['z']:+6.1f} | generator {g['mean']:+.4f} (SD {g['sd']:.4f}) {'MORE' if more else 'LESS' if less else ''}")
json.dump(res, open(OUT, 'w'), indent=1)
