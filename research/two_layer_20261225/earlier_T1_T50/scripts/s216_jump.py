"""T34 step 3: the jump in ink at each space, freed of page, glyphs measured and place; and how well it ranks spaces I labelled by eye.   Usage: python3 s216_jump.py dev | heldout"""
import sys, csv, json, pickle, re, collections, math, numpy as np
U = re.compile(r'c[ktpf]h|ch|sh|[a-z]').findall
def rd(p): return {int(r['id']): r for r in csv.DictReader(open(p))}
def table(path='work/T34/dark.csv', key='work/T33_inkkey_nodraw.pkl'):
    K = pickle.load(open(key, 'rb')); D = rd(path); ids = [i for i in sorted(D) if re.fullmatch('[a-z]+', K[i]['L']) and re.fullmatch('[a-z]+', K[i]['R'])]; f = lambda r, k: float(r[k]) if r[k] not in ('', 'nan') else np.nan; V = {k: np.array([f(D[i], k) for i in ids]) for k in D[ids[0]] if k != 'id'}; return np.array(ids), [K[i] for i in ids], V
def free(y, *cats, n=12):
    """additive effects of the categories out (means, least squares by sweeps); rare values pooled"""
    e = np.array(y, float); ok = np.isfinite(e); e = e - e[ok].mean(); C = []
    for c in cats: cnt = collections.Counter(x for x, o in zip(c, ok) if o); g = collections.defaultdict(list); [g[x if cnt[x] >= 8 else 'rare'].append(i) for i, (x, o) in enumerate(zip(c, ok)) if o]; C.append([np.array(v) for v in g.values()])
    for _ in range(n):
        for G in C:
            for v in G: e[v] -= e[v].mean()
    return e
def cats(K):
    L = [U(k['L']) for k in K]; R = [U(k['R']) for k in K]; return dict(pg=[k['f'] for k in K], l1=[x[-1] for x in L], l2=[x[-2] if len(x) > 1 else '-' for x in L], r1=[x[0] for x in R], r2=[x[1] if len(x) > 1 else '-' for x in R], line=[(k['f'], k['line']) for k in K], place=[min(k['i'], 8) for k in K], rp=[min(k['n'] - k['i'], 4) for k in K])
def auc(x, y): a, b = x[y == 1], x[y == 0]; return float(np.mean((a[:, None] > b[None]) + .5 * (a[:, None] == b[None])))
def variants(V, c):
    o = {}
    for q in ('core', 'load'):
        s, a = V[f'R_start_{q}'], V[f'R_all_{q}']; e, b = V[f'L_end_{q}'], V[f'L_all_{q}']; o[f'{q}, edge parts, raw'] = s - e; o[f'{q}, edge parts'] = free(s - e, c['pg'], c['l1'], c['l2'], c['r1'], c['r2']); o[f'{q}, whole vords'] = free(a - b, c['pg'], c['l1'], c['l2'], c['r1'], c['r2']); o[f'{q}, both'] = (o[f'{q}, edge parts'] + o[f'{q}, whole vords']) / 2
    z = lambda x: x / np.nanstd(x); o['core and load, edge parts'] = z(o['core, edge parts']) + z(o['load, edge parts']); o['core and load, both'] = z(o['core, both']) + z(o['load, both']); return o
if __name__ == '__main__':
    M = sys.argv[1]; ids, K, V = table(); c = cats(K); Y = {int(k): v for k, v in json.load(open(f'work/T34/labels_{M}.json')).items()}; pos = {i: j for j, i in enumerate(ids)}; ix = np.array([pos[i] for i in Y if i in pos]); y = np.array([Y[i] for i in Y if i in pos]); print(M, 'labelled', len(Y), 'measured', len(ix), {k: int((y == k).sum()) for k in (0, 1, 2)}); w = y != 1; O = {}
    for nm, x in variants(V, c).items(): v = x[ix]; ok = w & np.isfinite(v); O[nm] = [auc(v[ok], (y[ok] == 2).astype(int)), float(np.nanmean(v[y == 0])), float(np.nanmean(v[y == 1])), float(np.nanmean(v[y == 2]))]; print(f'   {nm:32s} AUC clear against none {O[nm][0]:.3f} | mean jump: none {O[nm][1]:+.3f}, perhaps {O[nm][2]:+.3f}, clear {O[nm][3]:+.3f}')
    json.dump(O, open(f'work/T34/auc_{M}.json', 'w'), indent=1)
