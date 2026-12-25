"""T31 PLANT: does the count of places start again after a drawing, and is the join cut there?
Lines = list of (page, [stretch, ...]), a stretch = [vord units, ...].   Usage: python3 s180_plant.py dev | heldout"""
import sys, os, json, pickle, collections, re, numpy as np
sys.path.insert(0, '/home/claude/scripts'); os.chdir('/home/claude')
KIND = {'ch': 0, 'sh': 1, 'd': 2, 'o': 3, 'q': 4, 'y': 5, 's': 6, 'k': 7, 't': 7, 'p': 7, 'f': 7, 'ckh': 8, 'cth': 8, 'cph': 8, 'cfh': 8}; K = 10; TOP = 7
kind = lambda w: KIND.get(w[0], 9); GRID = np.linspace(-1, 2, 301); KAPPA = 20.0
class Place:
    """forecasts of the first glyph by place, from the uninterrupted lines (5+ vords) of all OTHER pages"""
    def __init__(s, lines):
        s.whole = collections.defaultdict(list); s.cut = []
        for pg, S in lines:
            if len(S) == 1: s.whole[pg].append(S[0])
            else: s.cut.append((pg, S))
        s.pages = sorted({pg for pg, _ in lines}); N = {p: np.zeros((TOP + 1, K)) for p in s.pages}; s.ends = {p: [] for p in s.pages}
        for p, L in s.whole.items():
            for ws in L:
                n = len(ws)
                if n < 5: continue
                for i in range(2, n - 1): N[p][min(i, TOP), kind(ws[i - 1])] += 1
                s.ends[p].append((min(n - 1, TOP), kind(ws[n - 2])))
        tot = sum(N.values()); s.prof = {}; s.E = {}
        for p in s.pages:
            M = tot - N[p]; q = M.sum(0) + .5; q = q / q.sum(); pr = (M + 5 * q) / (M.sum(1, keepdims=True) + 5); s.prof[p] = pr
            ob = np.zeros(K); ex = np.zeros(K)
            for r in s.pages:
                if r != p:
                    for i, k in s.ends[r]: ob[k] += 1; ex += pr[i]
            s.E[p] = (ob + KAPPA * q) / (ex + KAPPA * q)
        s.q = tot.sum(0) / tot.sum()
    def vec(s, p, i, end): v = s.prof[p][min(i, TOP)] * (s.E[p] if end else 1.0); return v / v.sum()
    def page(s, p, skip=(), firsts=()):
        """the page's own habits: seen over forecast, from its uninterrupted lines and the first stretches of its cut lines"""
        ob = np.zeros(K); ex = np.zeros(K)
        for j, ws in enumerate(s.whole[p]):
            if j in skip or len(ws) < 5: continue
            for i in range(2, len(ws)): ob[kind(ws[i - 1])] += 1; ex += s.vec(p, i, i == len(ws) - 1)
        for ws in firsts:
            for i in range(2, len(ws)): ob[kind(ws[i - 1])] += 1; ex += s.vec(p, i, False)
        return (ob + KAPPA * s.q) / (ex + KAPPA * s.q)
    def rows(s, p, S, F):
        """(restart forecast, carry-on forecast) of the glyph seen, for the scored vords of a cut line"""
        out = []; done = len(S[0])
        for j in range(1, len(S)):
            b = len(S[j]); final = j == len(S) - 1
            for k in range(2, b):
                end = final and k == b - 1; r = s.vec(p, k, end) * F; c = s.vec(p, done + k, end) * F; g = kind(S[j][k - 1]); out.append((r[g] / r.sum(), c[g] / c.sum(), k, done + k, g))
            done += b
        return out
def weight(R):
    a = np.array([(x[0], x[1]) for x in R]); m = GRID[:, None] * a[:, 0] + (1 - GRID[:, None]) * a[:, 1]; ll = np.where((m > 1e-6).all(1), np.log(np.maximum(m, 1e-6)).sum(1), -np.inf); return float(GRID[int(np.argmax(ll))])
def score(M):
    """real cut lines: rows by page"""
    by = collections.defaultdict(list); f = collections.defaultdict(list); [f[p].append(S[0]) for p, S in M.cut]; F = {p: M.page(p, firsts=f[p]) for p in f}
    for p, S in M.cut: by[p] += M.rows(p, S, F[p])
    return {p: r for p, r in by.items() if r}
def boot(by, rg, n=1000): ps = list(by); return np.array([weight([x for i in rg.integers(0, len(ps), len(ps)) for x in by[ps[i]]]) for _ in range(n)])
def planted(M, sizes, lam, rg):
    """uninterrupted lines cut at the real sizes; each later stretch is left as it is (carries on) or, with chance lam, swapped for the opening of another line of the page (restarts)"""
    R = []; pool = [(p, j) for p in s_pages(M) for j, ws in enumerate(M.whole[p]) if len(ws) >= 5]; ordr = rg.permutation(len(pool)); t = 0; full = {}
    for sz in sizes:
        need = sum(sz[1:]) + 1; tries = 0
        while tries < 400:
            p, j = pool[ordr[t % len(pool)]]; t += 1; tries += 1
            if len(M.whole[p][j]) >= need: break
        ws = M.whole[p][j]; a = len(ws) - sum(sz[1:]); S = [ws[:a]]; pos = a; skip = {j}
        for b in sz[1:]:
            piece = ws[pos:pos + b]; pos += b
            if rg.random() < lam:
                don = [d for d, w in enumerate(M.whole[p]) if d != j and len(w) >= max(5, b + 2)]
                if don: d = don[int(rg.integers(len(don)))]; piece = M.whole[p][d][:b]; skip.add(d)
            S.append(piece)
        key = (p, tuple(sorted(skip)));
        if key not in full: full[key] = M.page(p, skip=skip)
        R += M.rows(p, S, full[key])
    return R
def s_pages(M): return [p for p in M.pages if sum(len(w) >= 5 for w in M.whole[p]) >= 2]
def curve(M, sizes, rg, reps, lams=(0, .25, .5, .75, 1)): return {l: np.array([weight(planted(M, sizes, l, rg)) for _ in range(reps)]) for l in lams}
# ------------------------------------------------------------------ the join
def pairs(M, where):
    """(page, last unit, first kind): inside uninterrupted lines; across a drawing"""
    if where == 'inside': return [(p, ws[i - 1][-1], kind(ws[i])) for p in M.pages for ws in M.whole[p] for i in range(2, len(ws) - 1)]
    return [(p, S[j][-1][-1], kind(S[j + 1][0])) for p, S in M.cut for j in range(len(S) - 1)]
class Join:
    def __init__(s, M, a=5.0):
        P = pairs(M, 'inside'); s.L = {l: i for i, l in enumerate(sorted({x[1] for x in P}))}; N = {p: np.zeros((len(s.L) + 1, K)) for p in M.pages}
        for p, l, f in P: N[p][s.L[l], f] += 1
        tot = sum(N.values()); s.W = {}
        for p in M.pages: m = tot - N[p]; q = (m.sum(0) + .5) / (m.sum() + .5 * K); s.W[p] = np.log2((m + a * q) / (m.sum(1, keepdims=True) + a) / q)
    def keep(s, P):
        """bits the inside-the-line table gives on these pairs, above partners shuffled within the page; by page: (sum over pairs, pairs)"""
        by = collections.defaultdict(list); [by[p].append((s.L.get(l, len(s.L)), f)) for p, l, f in P]; out = {}
        for p, v in by.items():
            if len(v) < 2: continue
            l = np.array([x[0] for x in v]); f = np.array([x[1] for x in v]); m = s.W[p][l][:, f]; n = len(v); out[p] = ((np.trace(m) - m.mean() * n) * n / (n - 1), n)
        return out
def bits(o): return sum(a for a, _ in o.values()) / sum(n for _, n in o.values())
def bboot(o, rg, n=2000): v = np.array(list(o.values())); ix = rg.integers(0, len(v), (n, len(v))); return v[ix, 0].sum(1) / v[ix, 1].sum(1)
def built(pk): U = re.compile(r'c[ktpf]h|ch|sh|[a-z]').findall; b = pickle.load(open(pk, 'rb'))['BUILT']; return [(i, [[U(w) for w in l['vords'] if U(w)]]) for i, p in enumerate(b) for l in p['lines'] if any(U(w) for w in l['vords'])]
def sizes(layer='ZL'):
    from s179_stretches import stretches; return [tuple(len(s) for s in r['S']) for r in stretches(layer) if len(r['S']) > 1]
if __name__ == '__main__':
    d = sys.argv[1] == 'dev'; SZ = sizes(); rg = np.random.default_rng(31 if d else 32); OUT = {}
    for tag, f in ((('n4lean4', 0), ('n4lean', 0)) if d else (('n4lean4', 2), ('n4lean', 3), ('n4lean4', 4), ('n4many', 1))):
        M = Place(built(f'work/T25_build_{tag}_{f}.pkl')); C = curve(M, SZ, rg, 40); OUT[f'{tag} {f}'] = {str(l): (float(x.mean()), float(x.std())) for l, x in C.items()}; print(f'{tag} draw {f}: planted share of restarts -> weight found: ' + ' | '.join(f'{l}: {x.mean():+.2f} (SD {x.std():.2f})' for l, x in C.items()), flush=True)
    json.dump(OUT, open(f'work/T31_{sys.argv[1]}.json', 'w'), indent=1)
