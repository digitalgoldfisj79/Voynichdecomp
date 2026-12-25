"""T58: the fronts leaf split by the first glyph of the sign. Built on t57_two_leaves; fresh code."""
import sys, re, collections
sys.path.insert(0, '/home/claude/fresh_20261223/scripts')
from t57_two_leaves import *
KIND = {'K1': lambda s: '', 'K2': lambda s: 'e' if s[0] == 'e' else 'rest', 'K3': lambda s: s[0] if s[0] in 'ea' else 'oy', 'K4': lambda s: s[0]}
KINDS = {'K1': [''], 'K2': ['e', 'rest'], 'K3': ['e', 'a', 'oy'], 'K4': ['e', 'a', 'o', 'y']}
ROWS7 = ('para', 'line', 'y', 'n', 'r', 'l', 'other')
def gcells(g):
    return [((a, b), 1 / 18) for a in range(1, 7) for b in range(1, 4)] if g == 'H18' else cells(g)
def gread(g, d): return {'S11': (sum(d),), 'H18': (d[0], (d[1] + 1) // 2), 'P36': d}[g]
def fill(cnt, g):
    n = sum(cnt.values()); left = {f: c / n for f, c in cnt.items()}; row = {}
    for c, p in sorted(gcells(g), key=lambda x: (-x[1], x[0])): f = max(sorted(left), key=lambda f: left[f]); row[c] = f; left[f] -= p
    return row
def leaves2(L, props, k, g, least=12):
    F = collections.defaultdict(collections.Counter); U = collections.defaultdict(collections.Counter); S = collections.Counter()
    for _, lines in L:
        for para, ln in lines:
            for i, w in enumerate(ln):
                if not re.fullmatch(r'[a-wyz]+', w): continue
                fr, sg = split(w)
                if sg is None: continue
                S[sg] += 1; r = row_of(ln[i - 1] if i else None, i == 0, para); F[(r, KIND[k](sg))][fr] += 1; U[r][fr] += 1
    signs = [s for s, _ in sorted(S.items(), key=lambda x: (-x[1], x[0]))]; assert len(signs) >= len(props)
    return dict(zip(props, signs)), {(r, q): fill(F[(r, q)] if sum(F[(r, q)].values()) >= least else U[r], g) for r in ROWS7 for q in KINDS[k]}
def write2(L, content, l1, l2, k, g, double, rng):
    P, said = [], []
    for (f, lines), items in zip(L, content):
        pg, sg, it = [], [], iter(items)
        for para, ln in lines:
            out, so, prev, pf = [], [], None, None
            for i in range(len(ln)):
                prop = next(it); s = l1[prop]; d = (rng.randint(1, 6), rng.randint(1, 6))
                fr = pf if d[0] == d[1] and d[0] <= double and pf is not None else l2[(row_of(prev, i == 0, para), KIND[k](s))][gread(g, d)]
                w = fr + s; out.append(w); so.append(prop); prev, pf = w, fr
            pg.append(out); sg.append(so)
        P.append(pg); said.append(sg)
    return P, said
def ncells(l1, l2): return len(l1) + sum(len(r) for r in l2.values())
