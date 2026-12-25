"""T34 step 5: the run.  Q1 dips and the width of the space; Q2 the link at dips.   Usage: python3 s222_dips_real.py"""
import sys; exec(compile(open('/home/claude/scripts/s221_link_slope.py').read().rsplit("if __name__ ==", 1)[0], 's221', 'exec'), globals())
def bypage(x, y, pg, rg, n=2000):
    """slope of y on x (both already freed), SE by page"""
    u = sorted(set(pg)); ix = {p: i for i, p in enumerate(u)}; k = np.array([ix[p] for p in pg]); x = x - x.mean(); y = y - y.mean(); a = np.bincount(k, x * y); b = np.bincount(k, x * x); s = rg.integers(0, len(u), (n, len(u))); return float(a.sum() / b.sum()), float((a[s].sum(1) / b[s].sum(1)).std())
def q2(X, rg, width='e', Jk='J', show=True, nm=''):
    pg, l, f = (np.array([x[k] if k == 'pg' else (x['L'][-1] if k == 'l' else x['R'][0]) for x in X], dtype=object) for k in ('pg', 'l', 'f')); J = np.array([x[Jk] for x in X]); e = np.array([x[width] for x in X]); cell = thirds(e); T = J2(list(zip(pg, l, f)), set(pg)); pd, _ = dipodds(J); Z = np.c_[np.ones(len(e)), pd - pd.mean(), np.clip(e, -1, 1.5)]; b, se = slopes(T, pg, l, f, Z, cell); o = dict(n=len(X), b=b.tolist(), se=se.tolist(), cut={})
    for a in (.8, .9): d, s, S = held(T, pg, l, f, J >= np.quantile(J, a), cell); o['cut'][str(a)] = [d, s, [[list(x) for x in y] for y in S]]
    if show: print(f"   {nm:36s} n {len(X):5d} | link lost at a dip: b {b[1]:+.2f} (SE {se[1]:.2f}; 95% {b[1] - 1.96 * se[1]:+.2f} to {b[1] + 1.96 * se[1]:+.2f}) | per character of space {b[2]:+.2f} ({se[2]:.2f}) | cut: top fifth minus rest {o['cut']['0.8'][0]:+.3f} ({o['cut']['0.8'][1]:.3f}), top tenth {o['cut']['0.9'][0]:+.3f} ({o['cut']['0.9'][1]:.3f})", flush=True)
    return o
if __name__ == '__main__':
    X = load4(); rg = np.random.default_rng(3422); OUT = {}; J = np.array([x['J'] for x in X]); pd, _ = dipodds(J); pg = [x['pg'] for x in X]
    print('Q1. do dips fall at the wide spaces?')
    for k, nm in (('e', 'ink'), ('eb', 'boxes')):
        e = np.array([x[k] for x in X]); s, se = bypage(np.clip(e, -1, 1.5), pd, pg, rg); g = np.digitize(e, np.quantile(e, [.2, .4, .6, .8])); w = np.array([x['w' if k == 'e' else 'box'] for x in X]); m = [float(pd[g == j].mean()) for j in range(5)]; tt = J >= np.quantile(J, .9); t = [float(tt[g == j].mean()) for j in range(5)]; OUT[f'Q1 {nm}'] = dict(slope=[s, se], by_fifth=m, top_tenth=t, width=[float(np.median(w[g == j])) for j in range(5)]); print(f'   {nm:6s} chance of a dip per character of extra space {s:+.3f} (SE {se:.3f}; {s / se:.1f} SE) | chance by fifths of the space {" ".join(f"{100 * v:.0f}%" for v in m)} | share in the top tenth of jumps {" ".join(f"{100 * v:.1f}%" for v in t)} (widths {" ".join(f"{v:.2f}" for v in OUT[f"Q1 {nm}"]["width"])})')
    print('Q2. is the link weaker at a dip, the space held?'); OUT['Q2'] = {}
    for nm, a in (('all, space by ink (DECIDES)', dict()), ('all, space by boxes', dict(width='eb'))): OUT['Q2'][nm] = q2(X, rg, nm=nm, **a)
    for h in '23': OUT['Q2'][f'hand {h}'] = q2([x for x in X if x['H'] == h], rg, nm=f'hand {h}, space by ink')
    json.dump(OUT, open('work/T34/real.json', 'w'), indent=1)
