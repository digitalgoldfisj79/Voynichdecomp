"""T33: do vords after the widest spaces open the way line starts do?
weight: 0 = like vords after ordinary spaces at the same places, 1 = like the reference start (first vords of lines that open no paragraph; or vords after a drawing).
M1 first glyph; M2 the rest of the vord given its first glyph; M4 mirrored for the vord before the space (last glyph; the rest given it) against line ends.
Usage: python3 s198_wide.py dev | heldout | power"""
import sys, os, re, json, pickle, collections, numpy as np
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1'); sys.path.insert(0, '/home/claude/scripts'); os.chdir('/home/claude')
from s179_stretches import FILES, clean, UNIT; U = UNIT.findall
KIND = {'ch': 'ch', 'sh': 'sh', 'd': 'd', 'o': 'o', 'q': 'q', 'y': 'y', 's': 's', 'k': 'G', 't': 'G', 'p': 'G', 'f': 'G', 'ckh': 'F', 'cth': 'F', 'cph': 'F', 'cfh': 'F'}; LAST = {'y', 'n', 'l', 'r', 'o', 's', 'm', 'd', 'g'}
TALL = {'k', 't', 'p', 'f', 'ckh', 'cth', 'cph', 'cfh'}
def key(w, end): return (KIND.get(w[0], 'x') if not end else (w[-1] if w[-1] in LAST else 'x'))
def feats(w, end):
    """the touching glyph's kind, and the rest of the vord as seen from it"""
    k = key(w, end); v = w[::-1] if end else w; a = v[1] if len(v) > 1 else '-'; z = v[-1] if len(v) > 1 else '-'; n = min(len(v), 7); t = any(x in TALL for x in v[1:]); return [('k', k)], [('a', a), ('ka', k, a), ('z', z), ('kz', k, z), ('n', n), ('kn', k, n), ('t', t), ('kt', k, t)]
def ridge_logit(X, y, lam):
    n, m = X.shape; b = np.zeros(m); b0 = np.log((y.mean() + 1e-9) / (1 - y.mean() + 1e-9))
    for _ in range(12):
        p = 1 / (1 + np.exp(-np.clip(X @ b + b0, -30, 30))); w = p * (1 - p) + 1e-6; g = X.T @ (y - p) - lam * b; g0 = (y - p).sum(); Xw = X * w[:, None]; H = np.zeros((m + 1, m + 1)); H[:m, :m] = X.T @ Xw + lam * np.eye(m); H[:m, m] = H[m, :m] = Xw.sum(0); H[m, m] = w.sum(); d = np.linalg.solve(H, np.r_[g, g0]); b += d[:m]; b0 += d[m]
        if np.abs(d).max() < 1e-5: break
    return b
class Like:
    """inn, ref, others: lists of (page, vord units, place).  Scores learned on a third of the pages, expectations taken on another third, applied to the last; 10 random divisions, all six turns."""
    def __init__(s, inn, ref, others=(), end=False, seed=0, divisions=10, lam=3.0):
        s.pool = list(inn) + list(ref) + list(others); N = len(s.pool); y = np.r_[np.zeros(len(inn)), np.ones(len(ref)), np.full(len(others), 2)]; s.ref0 = len(inn); s.oth0 = len(inn) + len(ref); pages = sorted({p for p, _, _ in s.pool}); ip = np.array([pages.index(p) for p, _, _ in s.pool]); s.page = ip; s.pages = pages; pl = np.array([min(max(q, 3), 6) - 3 for _, _, q in s.pool]); s.place = pl
        F = [feats(w, end) for _, w, _ in s.pool]; c = collections.Counter(f for (a, b), t in zip(F, y) if t < 2 for f in a + b); lab = {f: i for i, f in enumerate(sorted((f for f, n in c.items() if n >= 8), key=str))}; X = np.zeros((N, len(lab))); [X.__setitem__((i, lab[f]), 1) for i, (a, b) in enumerate(F) for f in a + b if f in lab]; ks = sorted({a[0][1] for a, _ in F}); k = np.array([ks.index(a[0][1]) for a, _ in F]); K1 = np.eye(len(ks))[k]; s.kinds = ks; s.k = k
        s.num1 = np.zeros((N, 4)); s.den1 = np.zeros((N, 4)); s.num2 = np.zeros((N, 4)); s.den2 = np.zeros((N, 4)); rg = np.random.default_rng([198, seed])
        for _ in range(divisions):
            g = rg.permutation(len(pages)) % 3
            for a, b, t in ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)):
                tr = (g[ip] == a) & (y < 2); b1 = ridge_logit(K1[tr], y[tr], 1.0); bA = ridge_logit(X[tr], y[tr], lam); z1 = K1 @ b1; zA = X @ bA; z2 = zA - np.array([zA[tr & (k == j)].mean() if (tr & (k == j)).any() else 0 for j in range(len(ks))])[k]
                e0 = (g[ip] == b) & (y == 0); e1 = (g[ip] == b) & (y == 1); ap = g[ip] == t
                m1 = np.array([z1[e0 & (pl == q)].mean() if (e0 & (pl == q)).sum() > 5 else z1[e0].mean() for q in range(4)]); D1 = z1[e1].mean() - m1                                        # first glyph: by place
                s.num1[ap] += D1 * (z1[ap][:, None] - m1); s.den1[ap] += D1 ** 2
                mi = np.full(len(ks), np.nan); ml = np.full(len(ks), np.nan)
                for j in range(len(ks)):
                    if (e0 & (k == j)).sum() >= 8 and (e1 & (k == j)).sum() >= 6: mi[j] = z2[e0 & (k == j)].mean(); ml[j] = z2[e1 & (k == j)].mean()
                D2 = np.nan_to_num(ml - mi); r = z2 - np.nan_to_num(mi)[k]; ok = np.isfinite(mi)[k]; pq = np.array([r[e0 & ok & (pl == q)].mean() if (e0 & ok & (pl == q)).sum() > 5 else 0 for q in range(4)]); w = D2[k] * ok                                      # the rest: within the same first glyph, by place
                s.num2[ap] += (w[ap])[:, None] * (r[ap][:, None] - pq); s.den2[ap] += (w[ap] ** 2)[:, None]
    def rows(s, ix, places=None):
        q = s.place[ix] if places is None else np.minimum(np.maximum(places, 3), 6) - 3; return np.stack([s.num1[ix, q], s.den1[ix, q], s.num2[ix, q], s.den2[ix, q]], 1)
def lam(R): t = R.sum(0); return t[0] / t[1], t[2] / t[3]
def boot(R, pg, rg, n=2000): u = np.unique(pg); T = np.array([R[pg == p].sum(0) for p in u]); ix = rg.integers(0, len(u), (n, len(u))); t = T[ix].sum(1); return t[:, 0] / t[:, 1], t[:, 2] / t[:, 3]
def planted(L, nwide, places, share, rg):
    """a random set of ordinary vords at the places of the widest ones, a share of them swapped for a reference start of the same page"""
    inn = np.arange(L.ref0); by = {q: rg.permutation(inn[L.place[inn] == q]) for q in range(4)}; pos = collections.Counter(); ix = []
    for q in places: ix.append(by[q][pos[q] % len(by[q])]); pos[q] += 1
    ix = np.array(ix); pl = L.place[ix] + 3; refs = collections.defaultdict(list); [refs[L.page[i]].append(i) for i in range(L.ref0, L.oth0)]
    for j in range(len(ix)):
        if rg.random() < share and refs[L.page[ix[j]]]: r = refs[L.page[ix[j]]]; ix[j] = r[int(rg.integers(len(r)))]
    return L.rows(ix, pl)
def curve(L, places, rg, reps=200, shares=(0, .36, .72, 1)): return {str(h): np.array([lam(planted(L, len(places), places, h, rg)) for _ in range(reps)]) for h in shares}
def show(nm, C):
    for m, lab in ((0, 'first glyph'), (1, 'the rest')): v = {h: (x[:, m].mean(), x[:, m].std()) for h, x in C.items()}; print(f'   {nm:26s} {lab:12s} planted -> found: ' + ' | '.join(f'{h}: {a:+.2f} (SD {b:.2f})' for h, (a, b) in v.items()) + f' | 0 and 0.72 stand {(v["0.72"][0] - v["0"][0]) / max(v["0"][1], v["0.72"][1]):.1f} SD apart', flush=True)
def built(pk, end=False):
    B = pickle.load(open(pk, 'rb'))['BUILT']; inn, ref = [], []
    for p, b in enumerate(B):
        for l in b['lines']:
            w = [U(x) for x in l['vords']]; w = [x for x in w if x]; n = len(w)
            if not end and not l['pf'] and n > 1: ref.append((p, w[0], 1))
            if end and n > 1: ref.append((p, w[-1], n))
            inn += [(p, w[i], (i + 1) if not end else (n - i + 1)) for i in (range(2, n - 1) if not end else range(1, n - 2))]
    return inn, ref
if __name__ == '__main__':
    M = sys.argv[1]; rg = np.random.default_rng(3398 if M == 'dev' else 3399); OUT = {}
    for tag, d in ((('n4lean', 0), ('n4lean4', 1)) if M == 'dev' else (('n4lean', 2), ('n4many', 3), ('n4lean4', 4))):
        for end in (False, True):
            inn, ref = built(f'work/T25_build_{tag}_{d}.pkl', end); L = Like(inn, ref, end=end); q = L.place[rg.choice(L.ref0, 540, replace=False)]; C = curve(L, q, rg, 100); print(f'{tag} build {d}, {"line ends" if end else "line starts"}: ordinary {len(inn)}, reference {len(ref)}'); show('', C); OUT[f'{tag} {d} {"end" if end else "start"}'] = {h: [x.mean(0).tolist(), x.std(0).tolist()] for h, x in C.items()}
    json.dump(OUT, open(f'work/T33_{M}.json', 'w'), indent=1)
