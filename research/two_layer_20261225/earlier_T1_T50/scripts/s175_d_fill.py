"""T29c: do d- vords take up the extra room?  Share of each first glyph in the interior of a line against the line's real width and its number of vords.  Usage: python3 s175_d_fill.py"""
import sys; sys.argv = ['x', 'none']; exec(compile(open('/home/claude/scripts/s173_room_bounds.py').read().rsplit("if __name__ ==", 1)[0], "s173", "exec"), globals()); OUT = {}
for layer in ('ZLZB', 'TTLI'):
    P, last, U, names = herbalA(layer); W = widths(names, P, U); L = [(p, l) for p, pg in enumerate(P) for l in pg]; use = [i for i, (p, l) in enumerate(L) if len(l) >= 5 and i not in last and i in W]; pg = np.array([L[i][0] for i in use]); x = np.array([W[i] for i in use]) * 10; n = np.array([len(L[i][1]) for i in use], float); I = [[U(w)[0] for w in L[i][1][1:-1]] for i in use]; print(f'\n{layer}: {len(use)} lines')
    for f in ('d', 'ch', 'sh', 'o', 'q', 'k', 'y', 'cth', 's'): s = np.array([np.mean([q == f for q in l]) for l in I]); a, b = room(s, x, pg), room(s, n, pg); OUT[f'{layer} {f}'] = (a, b); print(f'   {f:3s} share {s.mean():.1%} | per tenth of page width {a[0]:+.2%} (SD {a[1]:.2%}; {a[2]:+.1f}) | per extra vord {b[0]:+.2%} (SD {b[1]:.2%}; {b[2]:+.1f})')
    rg = np.random.default_rng(175); pool = [f for l in I for f in l]; res = {}
    for share in (1.0, .5, .3):
        z = []
        for _ in range(200):
            J = [[pool[k] for k in rg.integers(len(pool), size=len(l))] for l in I]; J = [[('d' if (i >= 3 and t) else q) for i, q in enumerate(l)] for l, t in zip(J, rg.random(len(J)) < share)]; z.append(room(np.array([np.mean([q == 'd' for q in l]) for l in J]), x, pg)[2])
        res[share] = (float(np.mean(z)), float(np.mean(np.array(z) >= 3))); print(f'   planted: every vord after the fourth place a d- vord in {share:.0%} of lines: {res[share][0]:+.1f} SD, found {res[share][1]:.0%}')
    OUT[layer + ' power'] = res
json.dump(OUT, open('work/T29_dfill.json', 'w'), indent=1)
