# naive baseline: same page tie on the plain first glyph and first two glyphs, no front/sign cut
import sys
_s = open('/home/claude/fresh_20261223/scripts/t65_bounds.py').read().split("\nprint('==', sec")[0]; exec(_s)
def tiex(pages, key):
    P_, X = [], []
    for i, (_, ws) in enumerate(pages):
        for w in ws: P_.append(i); X.append(key(w))
    P_ = np.array(P_); _, X = np.unique(X, return_inverse=True); n = len(X); nx = X.max() + 1
    def I(x): c = np.bincount(P_ * nx + x, minlength=(P_.max() + 1) * nx).reshape(-1, nx) / n; a = c.sum(1, keepdims=True); b = c.sum(0, keepdims=True); m = c > 0; return float((c[m] * np.log2((c / (a @ b + 1e-300))[m])).sum())
    s = [I(nr.permutation(X)) for _ in range(100)]; return I(X) - np.mean(s), np.std(s, ddof=1)
K = {'first glyph': lambda w: glyphs(w)[0], 'first two': lambda w: ''.join(glyphs(w)[:2]), 'last glyph': lambda w: glyphs(w)[-1]}
def allp(W, key, n=None):
    r = m = q = 0
    for on, _ in parts:
        pg = mkp(W, on) if n is None else [(k, ws[:n]) for k, ws in leafpages(W, on).items() if len(ws) >= n]
        w = sum(len(x) for _, x in pg); a, s = tiex(pg, key); r += w * a; q += w * s; m += w
    return r / m, q / m
for nm, key in K.items():
    print(f"{sec} | {nm}: " + ' | '.join(f"{a}: pages {np.mean([allp(W, key)[0] for W in Ws]):.3f}" + (f" (null SD {allp(Ws[0], key)[1]:.3f})" if a == 'manuscript' else '') + f", first 120 of a leaf {np.mean([allp(W, key, 120)[0] for W in Ws]):.3f}" for a, Ws in arms.items()), flush=True)
