"""T33: the fronted-bench count with widths as measured (only the page taken out), so nothing about the glyphs has been corrected.   Usage: python3 s210_fronted_raw.py"""
import sys; sys.argv = ['x', 'none']; exec(compile(open('/home/claude/scripts/s204_clean.py').read().split("\nif __name__ ==", 1)[0], 's204', 'exec'), globals())
SM = {'y', 'd', 's', 'o', 'q', 'l', 'r'}
def bench(V): c = [v for v in V if v[1][0] in ('ch', 'sh') or (v[1][0] in SM and len(v[1]) > 1 and v[1][1] in ('ch', 'sh'))]; return sum(v[1][0] in SM for v in c), len(c)
if __name__ == '__main__':
    pages = herbal_pages(); IK = inkw(); OUT = {}
    for nm, keep, width in (('herbal A, boxes', lambda r: r['f'] in pages, lambda r: r['w']), ('hands 2 and 3, ink', lambda r: r['H'] in '23' and r['Lang'] == 'B', lambda r: IK.get((r['f'], r['ln'], r['i'])))):
        X, w, e, nb, T, LS, LE, R, Lb = sets4(keep, width)
        for lab, z in (('page only taken out', typical(w, [r['f'] for r in X])), ('page and both glyphs taken out', e)):
            g = fifths(z); v = [bench([a for a, b in zip(R, g) if b == j]) for j in range(5)]; q = z >= np.quantile(z, .9); t = bench([a for a, b in zip(R, q) if b]); OUT[f'{nm}, {lab}'] = v + [t]; print(f'   {nm:20s} {lab:32s} fronted, narrowest to widest fifth: ' + '  '.join(f'{a / b:.0%} ({b})' for a, b in v) + f' | widest tenth {t[0] / t[1]:.0%} ({t[1]})')
        s = bench(LS); OUT[f'{nm}, line starts'] = s; print(f'   {nm:20s} line starts {s[0] / s[1]:.0%} ({s[1]})')
    json.dump(OUT, open('work/T33_fronted_raw.json', 'w'), indent=1)
