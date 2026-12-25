"""T33: what are the very widest spaces?  Are any of them at a drawing ZL marks?  Is Takahashi's zero his reading or the lines he agrees on?"""
import sys; sys.argv = ['x', 'none']; exec(compile(open("/home/claude/scripts/s201_wide_elsewhere.py").read().split("\nif __name__ ==", 1)[0], 's201', 'exec'), globals())
if __name__ == '__main__':
    rg = np.random.default_rng(3202); OUT = {}; pages = herbal_pages(); X, w, e, T, LS, LE, top, R, Lb, AP, BP = setup(pages); d = pickle.load(open('work/s76_breaks.pkl', 'rb')); print('atlas header:', str(d['hdr'])[:900])
    at = []                                                                                     # is this break at ZL's own drawing mark?
    for r in X:
        t = T.get((r['f'], str(r['ln'])))
        if t is None or sum(map(len, t['S'])) != NB[(r['f'], r['ln'])] + 1: at.append(-1); continue
        cuts = np.cumsum([len(s) for s in t['S']])[:-1] - 1; at.append(int(r['i'] in cuts))
    at = np.array(at); has = np.array([len(T[(r['f'], str(r['ln']))]['S']) > 1 if (r['f'], str(r['ln'])) in T else False for r in X]); q = lambda a: e >= np.quantile(e, a)
    print('plain spaces that sit at a drawing mark in ZL:', (at == 1).sum(), '| line not matched word for word:', (at < 0).sum()); [print(f'   {nm:16s} n {m.sum():4d} | at a drawing mark {(at[m] == 1).mean():.1%} | in a line with a drawing {has[m].mean():.0%} | median width {np.median(w[m]):.2f}, widest {w[m].max():.2f}') for nm, m in (('all', q(0)), ('widest fifth', q(.8)), ('widest tenth', q(.9)), ('widest 20th', q(.95)))]
    nodraw = at == 0; print('\nHERBAL A without the ones at a drawing mark')
    Xc = [v for v, z in zip(R, nodraw) if z]; ec = e[nodraw]; Lc = [v for v, z in zip(Lb, nodraw) if z]
    for a, nm in ((.8, 'widest fifth'), (.9, 'widest tenth'), (.95, 'widest twentieth')): say(f'after, no drawing marks: {nm}', *take(Xc, LS, ec >= np.quantile(ec, a), rg)); say(f'before, no drawing marks: {nm}', *take(Lc, LE, ec >= np.quantile(ec, a), rg, True))
    TT = text(pages, 'IT'); both, Rt, Rz, et = [], [], [], []; diff = 0
    for r, x in zip(X, e):
        t = TT.get((r['f'], str(r['ln']))); z = T.get((r['f'], str(r['ln'])))
        if t and sum(map(len, t['S'])) == NB[(r['f'], r['ln'])] + 1: v = [y for s in t['S'] for y in s][r['i'] + 1]; Rt.append((r['f'], v, r['i'] + 2)); Rz.append((r['f'], U(r['R']), r['i'] + 2)); et.append(x); diff += v != U(r['R'])
    et = np.array(et); Lt = [(p, t['S'][0][0], 1) for (p, _), t in TT.items() if not t['first']]; print(f'\nlines where Takahashi has the same number of vords: {len(et)} spaces; vord read differently {diff / len(et):.0%}'); k = et >= np.quantile(et, .8); say("same spaces, Takahashi's glyphs, after: widest fifth", *take(Rt, Lt, k, rg)); say("same spaces, ZL's glyphs, after: widest fifth", *take(Rz, LS, k, rg)); k = et <= np.quantile(et, .2); say("same spaces, Takahashi's glyphs, after: narrowest fifth", *take(Rt, Lt, k, rg)); say("same spaces, ZL's glyphs, after: narrowest fifth", *take(Rz, LS, k, rg))
    L = [len(v[1]) for v in Rz]; f = fifths(et); print("   glyphs per vord after, by fifths of the space, ZL on these lines: " + '  '.join(f'{np.mean([a for a, z in zip(L, f) if z == j]):.2f}' for j in range(5)) + " | Takahashi: " + '  '.join(f'{np.mean([len(v[1]) for v, z in zip(Rt, f) if z == j]):.2f}' for j in range(5)))
    for nm, m in (('all', q(0)), ('narrowest fifth', ~q(.2)), ('widest fifth', q(.8)), ('widest tenth', q(.9))): V = [v[1] for v, z in zip(Lb, m) if z]; z = collections.Counter(v[-1] for v in V); print(f'   vord before, {nm:16s} glyphs {np.mean([len(v) for v in V]):.2f} | one or two glyphs {np.mean([len(v) <= 2 for v in V]):.0%} | ends y {z["y"] / len(V):.0%} n {z["n"] / len(V):.0%} m or g {(z["m"] + z["g"]) / len(V):.1%}')
    V = [v[1] for v in LE]; z = collections.Counter(v[-1] for v in V); print(f'   line ends                    glyphs {np.mean([len(v) for v in V]):.2f} | one or two glyphs {np.mean([len(v) <= 2 for v in V]):.0%} | ends y {z["y"] / len(V):.0%} n {z["n"] / len(V):.0%} m or g {(z["m"] + z["g"]) / len(V):.1%}'); V = [v[1] for v in BP]; z = collections.Counter(v[-1] for v in V); print(f'   before a drawing             glyphs {np.mean([len(v) for v in V]):.2f} | one or two glyphs {np.mean([len(v) <= 2 for v in V]):.0%} | ends y {z["y"] / len(V):.0%} n {z["n"] / len(V):.0%} m or g {(z["m"] + z["g"]) / len(V):.1%}')
    json.dump(OUT, open('work/T33_very_wide.json', 'w'), indent=1)
