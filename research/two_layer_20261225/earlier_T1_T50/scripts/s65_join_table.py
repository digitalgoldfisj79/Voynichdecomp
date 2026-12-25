"""T8 descriptive: what the join and line rules look like in herbal A.  Contingency of (last EVA character of the vord before) x (opener field), within-line pairs,
and of (place in line) x (opener field); observed, expected under independence, ratio and each cell's contribution to the information (bits).
Same parse as s57_follows.py.   Usage: python3 -I s65_join_table.py"""
import sys, json, csv, math, collections
src = open('scripts/s57_follows.py').read().split("\nV = arrays(")[0]; sys.argv = ['s57', '/dev/null']; ns = {'__name__': 'F'}; exec(compile(src, 's57_head', 'exec'), ns)
L, U, parse = ns['L'], ns['U'], ns['parse']; pages = L.vms_pages(L.sections()['herbal A']); J = collections.Counter(); P = collections.Counter(); PL = ['line-first', 'line-last', 'inside', 'alone']
for p in pages:
    for ln in p:
        n = len(ln); prev = None
        for j, w in enumerate(ln):
            f = None if w.startswith('?') else parse(U(w))
            if f is None: prev = None; continue
            o = ''.join(f[0]) or '(none)'; P[(PL[3 if n == 1 else 0 if j == 0 else 1 if j == n - 1 else 2], o)] += 1
            if prev is not None: J[(prev[-1], o)] += 1
            prev = w
def cells(C, name):
    n = sum(C.values()); a = collections.Counter(); b = collections.Counter()
    for (x, y), c in C.items(): a[x] += c; b[y] += c
    rows = [(x, y, c, a[x] * b[y] / n, c / (a[x] * b[y] / n), c / n * math.log2(c * n / (a[x] * b[y]))) for (x, y), c in C.items()]; tot = sum(r[5] for r in rows); rows.sort(key=lambda r: -abs(r[5]))
    with open(f'out/pieces3/T8_{name}.csv', 'w', newline='') as fh:
        w = csv.writer(fh); w.writerow(['context', 'opener', 'observed', 'expected', 'ratio', 'bits_contributed']); [w.writerow([x, y, c, round(e, 1), round(r, 2), round(m, 4)]) for x, y, c, e, r, m in rows]
    print(f'--- {name}: pairs {n}, raw information {tot:.3f} bits; top cells (context, opener, observed, expected, ratio, bits)')
    for x, y, c, e, r, m in rows[:16]: print(f'   {x:10s} {y:7s} {c:5d} {e:7.1f} {r:5.2f} {m:+.4f}')
    return n, tot, a, b
n, tot, a, b = cells(J, 'join_table'); cells(P, 'line_table')
print('share of pairs by previous last character:', {k: round(v / n, 3) for k, v in a.most_common(9)}); print('openers:', {k: round(v / n, 3) for k, v in b.most_common(10)})
for prevc in ('y', 'n', 'l', 'r', 's', 'd', 'o', 'm'): 
    t = sum(c for (x, y), c in J.items() if x == prevc); print(f'after -{prevc} ({t}):', ', '.join(f"{y} {100 * c / t:.0f}% (x{c / t / (b[y] / n):.1f})" for (x, y), c in sorted(J.items(), key=lambda kv: -kv[1]) if x == prevc and c / t >= 0.06))
