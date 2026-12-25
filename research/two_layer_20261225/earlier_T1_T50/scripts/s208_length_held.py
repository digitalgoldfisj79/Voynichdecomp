"""T33 bound: the lean of the vord after a wide space, with the vord's length held as well as its first glyph.   Usage: python3 s208_length_held.py"""
import sys; sys.argv = ['x', 'none']; exec(compile(open('/home/claude/scripts/s204_clean.py').read().split("\nif __name__ ==", 1)[0], 's204', 'exec'), globals())
LB = lambda n: '1-2' if n <= 2 else ('5+' if n >= 5 else str(n))
def held_length(w, end):
    k = key(w, end) + '/' + LB(len(w)); v = w[::-1] if end else w; a = v[1] if len(v) > 1 else '-'; z = v[-1] if len(v) > 1 else '-'; t = any(x in TALL for x in v[1:]); f = key(w, end); return [('k', k)], [('a', a), ('fa', f, a), ('z', z), ('fz', f, z), ('t', t), ('ft', f, t)]
if __name__ == '__main__':
    pages = herbal_pages(); rg = np.random.default_rng(3208); OUT = {}
    for nm, keep in (('herbal A', lambda r: r['f'] in pages), ('hand 1, all pages', lambda r: r['H'] == '1' and r['Lang'] == 'A'), ('hands 2 and 3, boxes', lambda r: r['H'] in '23' and r['Lang'] == 'B')):
        X, w, e, nb, T, LS, LE, R, Lb = sets4(keep, lambda r: r['w']); t = e >= np.quantile(e, .8); lo = e <= np.quantile(e, .2); o = {}
        for lab, F in (('first glyph held', FE), ('first glyph and length held', held_length)):
            globals()['feats'] = F; a = take(R, LS, t, rg, False, 80)[0][1]; b = take(R, LS, lo, rg, False, 80)[0][1]; c = take(Lb, LE, t, rg, True, 80)[0][1]; o[lab] = [list(map(float, x)) for x in (a, b, c)]; print(f'   {nm:22s} {lab:28s} vord after, widest fifth {a[0]:+.2f} (SE {a[1]:.2f}, 95% {a[2]:+.2f} to {a[3]:+.2f}; power {a[4]:.1f}) | narrowest fifth {b[0]:+.2f} ({b[1]:.2f}) | vord before, widest fifth {c[0]:+.2f} ({c[1]:.2f})', flush=True)
        OUT[nm] = o
    json.dump(OUT, open('work/T33_length_held.json', 'w'), indent=1)
