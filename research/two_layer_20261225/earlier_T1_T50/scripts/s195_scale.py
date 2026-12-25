"""T32: B4 (later glyphs of the right vord) and the join's strength at every kind of break on one scale free of the glyph mix.   Usage: python3 s195_scale.py"""
import sys; sys.argv = ['x', 'none']; exec(compile(open('/home/claude/scripts/s194_fade_check.py').read().rsplit("if __name__ ==", 1)[0], 's194', 'exec'), globals())
def strength(T, pg, l, f, sel=None):
    """1 = the join as learned at plain spaces on other pages; partners drawn from the same page and the same kind of break; SE by page"""
    pg, l, f = (np.array(a, dtype=object) for a in (pg, l, f)); sel = np.ones(len(pg), bool) if sel is None else sel; S = []
    for p in sorted(set(pg[sel])):
        ix = np.where(sel & (pg == p))[0]
        if len(ix) > 1: S.append(np.array([[T.W[p][T.L.get(l[i], len(T.L)), KIND.get(f[j], 9)] for j in ix] for i in ix]) * np.log(2))
    t = 0.5
    def parts(t):
        u, h = [], 0.0
        for M in S: q = np.exp(t * M - (t * M).max(1, keepdims=True)); q /= q.sum(1, keepdims=True); m = (q * M).sum(1); u.append((np.diag(M) - m).sum()); h += ((q * M * M).sum(1) - m * m).sum()
        return np.array(u), h
    for _ in range(40):
        u, h = parts(t); d = np.clip(u.sum() / h, -.5, .5); t += d
        if abs(d) < 1e-7: break
    u, h = parts(t); return float(t), float(np.sqrt(u @ u) / h), int(sum(len(M) for M in S))
if __name__ == '__main__':
    one, two, ink = sets(); OK = {p[0] for p in herbal_pairs()[0]}; OUT = {}; rg = np.random.default_rng(3195)
    for nm, Y in (('hands 2 and 3, boxes', two), ('hands 2 and 3, ink', ink), ('hand 1, all pages', one)):
        L = Links([(y['pg'], y['L'], y['R']) for y in Y]); S = L.split(); w = np.array([y['w'] for y in Y]); F0 = Frame(Y, False); F1 = Frame(Y, True); bt = F0.slope(w, S['touch']); check(Y, S['touch']); O = dict(touch=bt); print(f'\nB4, {nm}: TOUCH {bt[0]:+.3f} (SE {bt[1]:.3f})')
        e = F0.res(w); pgx = F0.pg
        for lab, x in (('right-far and both-far', S['right'] + S['both']), ('both-far only', S['both']), ('left-far', S['left'])):
            b = F1.slope(w, x); pl = np.array([F1.slope(within(pgx, e, rg) + bt[0] * x, x)[0] for _ in range(60)]); nul = np.array([F1.slope(within(pgx, e, rg), x)[0] for _ in range(60)]); r = ratio(*b, *bt, rg); O[lab] = dict(slope=b, ratio=[float(v) for v in r], apart=float(abs(pl.mean() - nul.mean()) / max(pl.std(), nul.std()))); print(f'   {lab:24s} {b[0]:+.3f} (SE {b[1]:.3f}; {b[0] / b[1]:.1f} SE); ratio {r[0]:+.2f} (95% {r[1]:+.2f} to {r[2]:+.2f}); planted shape and link {O[lab]["apart"]:.1f} SD apart', flush=True)
        OUT['B4 ' + nm] = O
    # one scale, herbal A
    from s179_stretches import stretches
    for y in ('ZL', 'IT'):
        A = G87['junctions'](y); inn = [a for a in A if not a[6] and not a[7]]; dot = [a for a in inn if a[5] == '.']; T = J2([(a[0], a[3], a[4]) for a in dot], G87['OK']); col = lambda X: ([a[0] for a in X], [a[3] for a in X], [a[4] for a in X]); R0 = [r for r in stretches(y) if r['page'] in G87['OK']]; LB = [(u['page'], '', 0, u['S'][-1][-1][-1], v['S'][0][0][0]) for u, v in zip(R0, R0[1:]) if u['page'] == v['page'] and not v['first']]; o = {}
        com = [a for a in inn if a[5] == ',']
        for nm, X in (('doubtful spaces', com), ('plain spaces', dot), ('across a drawing', [a for a in A if a[5] == '|']), ("across the line's end", LB)):
            if len(X) > 50: o[nm] = strength(T, *col(X))
        if y == 'ZL':
            H = [q for q in one if q['pg'] in OK]; pg, l, f = [q['pg'] for q in H], [q['L'][-1] for q in H], [q['R'][0] for q in H]; w = np.array([q['w'] for q in H]); e = resid(w, l, f, pg); b = np.digitize(e, np.quantile(e, [1 / 3, 2 / 3]))
            for k, nm in enumerate(('narrowest third', 'middle third', 'widest third')): o[nm] = strength(T, pg, l, f, b == k)
            o['widest tenth'] = strength(T, pg, l, f, e >= np.quantile(e, .9)); o['widths'] = [float(np.median(w[b == k])) for k in range(3)] + [float(np.median(w[e >= np.quantile(e, .9)]))]
        OUT['scale ' + y] = o; print(f'\nherbal A, {y}: strength of the join (1 = plain spaces on other pages)'); [print(f'   {k:24s} {v[0]:.2f} (SE {v[1]:.2f}; {v[2]} pairs)') for k, v in o.items() if k != 'widths']
    json.dump(OUT, open('work/T32_scale.json', 'w'), indent=1)
