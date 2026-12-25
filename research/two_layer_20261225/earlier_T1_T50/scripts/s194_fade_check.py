"""T32: was T31b's fade of the join with the width of the space real, or a change in the mix of glyphs?   Usage: python3 s194_fade_check.py"""
import sys; sys.argv = ['x', 'none']; exec(compile(open('/home/claude/scripts/s193_widths.py').read().rsplit("if __name__ ==", 1)[0], 's193', 'exec'), globals())
G87 = {}; av = sys.argv; exec(compile(open('scripts/s187_join_bounds.py').read().rsplit("if __name__ ==", 1)[0], 's187', 'exec'), G87); J2, bits, KIND = G87['J2'], G87['bits'], G87['KIND']
def resid(w, *cats):
    M = [np.ones(len(w))]
    for c in cats: M += [np.array([x == v for x in c], float) for v in sorted(set(c))[1:]]
    M = np.array(M).T; return w - M @ np.linalg.lstsq(M, w, rcond=None)[0]
def run(nm, Y, rg, nsim=60):
    pg, l, f = [y['pg'] for y in Y], [y['L'][-1] for y in Y], [y['R'][0] for y in Y]; w = np.array([y['w'] for y in Y]); e = resid(w, l, f, pg); T = J2(list(zip(pg, l, f)), set(pg)); P, L_, F_ = (np.array(a, dtype=object) for a in (pg, l, f)); third = lambda e: np.digitize(e, np.quantile(e, [1 / 3, 2 / 3]))
    def J(b): return [bits(T.keep(list(zip(P[b == k], L_[b == k], F_[b == k])))) for k in range(3)]
    b = third(e); real = J(b); o = dict(n=len(Y), J=real)
    # (1) strength on a scale free of the mix: one slope per third, partners taken from the same page and third
    X = np.array([[T.W[p][T.L.get(a, len(T.L)), KIND.get(c, 9)] for c in ('ch', 'sh', 'd', 'o', 'q', 'y', 's', 'k', 'ckh', 'a')] for p, a in zip(pg, l)]) * np.log(2); fk = np.array([KIND.get(c, 9) for c in f]); pi = np.unique(pg, return_inverse=True)[1]
    def phi(sel):
        S = []
        for p in range(pi.max() + 1):
            ix = np.where(sel & (pi == p))[0]
            if len(ix) > 1: S.append((X[ix][:, fk[ix]], p))
        def fit(S):
            t = 1.0
            for _ in range(25):
                g = h = 0.0
                for M, _p in S: q = np.exp(t * M - (t * M).max(1, keepdims=True)); q /= q.sum(1, keepdims=True); m = (q * M).sum(1); g += (np.diag(M) - m).sum(); h += ((q * M * M).sum(1) - m * m).sum()
                t += g / h
                if abs(g / h) < 1e-6: break
            return t, h
        t, h = fit(S); u = np.array([(np.diag(M) - ((lambda q: (q / q.sum(1, keepdims=True) * M).sum(1))(np.exp(t * M - (t * M).max(1, keepdims=True))))).sum() for M, _ in S]); return t, float(np.sqrt((u @ u)) / h)
    ph = [phi(b == k) for k in range(3)]; o['phi'] = ph
    # (2) widths that cannot follow the pair: swapped among junctions with the same last glyph, or the same first glyph
    def swap(c):
        z = e.copy()
        for v in set(c): ix = np.where(np.array(c, dtype=object) == v)[0]; z[ix] = z[rg.permutation(ix)]
        return z
    for lab, c in (('same last glyph', l), ('same first glyph', f)): S = np.array([J(third(swap(c))) for _ in range(nsim)]); o[lab] = [S.mean(0).tolist(), S.std(0).tolist()]
    S = np.array([J(rg.permutation(b)) for _ in range(nsim)]); o['thirds dealt at random'] = [S.mean(0).tolist(), S.std(0).tolist()]
    fall = lambda v: v[0] - v[2]; near = lambda v: (v[0] + v[1]) / 2 - v[2]
    print(f'\n{nm}, n {len(Y)}\n   T31b measure, bits by third (narrow, middle, wide): ' + ', '.join(f'{x:.3f}' for x in real) + f' | narrow minus wide {fall(real):+.3f}, rest minus wide {near(real):+.3f}')
    for lab in ('same last glyph', 'same first glyph', 'thirds dealt at random'): m, s = o[lab]; print(f'   widths swapped, {lab:24s}: ' + ', '.join(f'{x:.3f} ({y:.3f})' for x, y in zip(m, s)) + f' | narrow minus wide {fall(m):+.3f} ({fall(m) / fall(real):.0%} of the real), rest minus wide {near(m):+.3f} ({near(m) / near(real):.0%})')
    d = (ph[0][0] + ph[1][0]) / 2 - ph[2][0]; se = np.sqrt((ph[0][1] ** 2 + ph[1][1] ** 2) / 4 + ph[2][1] ** 2); o['phi_diff'] = [d, float(se)]; print(f'   (1) strength free of the mix, by third: ' + ', '.join(f'{t:.2f} (SE {s:.2f})' for t, s in ph) + f' | rest minus wide {d:+.2f} (SE {se:.2f}; {d / se:.1f} SE)')
    top = lambda c, v: ', '.join(f'{np.mean(np.array(c, dtype=object)[b == k] == v):.0%}' for k in range(3)); sd = {v: float(np.std(e[np.array(l, dtype=object) == v])) for v, n in collections.Counter(l).items() if n > .04 * len(l)}; print('   mix by third: vords ending y ' + top(l, 'y') + ' | opening q ' + top(f, 'q') + ' | ending n ' + top(l, 'n') + ' | opening ch ' + top(f, 'ch') + ' || spread of the freed width by last glyph: ' + ', '.join(f'{k} {v:.2f}' for k, v in sorted(sd.items(), key=lambda x: x[1]))); return o
if __name__ == '__main__':
    one, two, ink = sets(); OK = {p[0] for p in herbal_pairs()[0]}; rg = np.random.default_rng(3194); OUT = {}
    for nm, Y in (('herbal A', [y for y in one if y['pg'] in OK]), ('hand 1, all pages', one), ('hands 2 and 3, boxes', two), ('hands 2 and 3, ink', ink)): OUT[nm] = run(nm, Y, rg)
    json.dump(OUT, open('work/T32_fade_check.json', 'w'), indent=1)
