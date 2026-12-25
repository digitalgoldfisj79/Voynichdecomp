"""T57: 'two leaves and two dice'. A closed-list notation worked with one roll and two look-ups a vord. Fresh code."""
import sys, re, random, collections, itertools, numpy as np
sys.path.insert(0, '/home/claude/fresh_20261223/scripts')
from t52_zl3b import parse
from t51_data import glyphs, fkey
BD = '/home/claude/up_BUILD_TEXTS/build_texts/'
MARK = {'ch', 'sh', 'cth', 'ckh', 'cph', 'cfh', 'k', 't', 'p', 'f'}; VOW = {'a', 'o', 'e', 'y'}
def split(w):
    """the reader's one rule -> (front, sign); sign None if nothing is left"""
    g = glyphs(w); m = max([i for i, x in enumerate(g) if x in MARK], default=-1)
    for j in range(m + 1, len(g)):
        if g[j] in VOW: return ''.join(g[:j]), ''.join(g[j:])
    return w, None
def layout(pages, fol):
    """[(folio, [(paragraph_first, [vords])])] paragraph loci of ZL3b"""
    out = []
    for f in fol:
        L = [(lo['first'], [p for s in lo['segs'] for w in s for p in w.split(',') if p]) for lo in pages[f]['loci'] if lo['type'] == 'P']
        out.append((f, [(a, l) for a, l in L if l]))
    return out
def row_of(prev, first_in_line, para):
    if first_in_line: return 'para' if para else 'line'
    e = glyphs(prev)[-1]; return e if e in ('y', 'n', 'r', 'l') else 'other'
def cells(kind):
    if kind == 'S6': return [((i,), 1 / 6) for i in range(1, 7)]
    if kind == 'S11': return [((s,), (6 - abs(s - 7)) / 36) for s in range(2, 13)]
    if kind == 'P36': return [((a, b), 1 / 36) for a in range(1, 7) for b in range(1, 7)]
def leaves(L, props, kind):
    """count both leaves on layout L; props = properties, commonest first"""
    F = collections.defaultdict(collections.Counter); S = collections.Counter()
    for _, lines in L:
        for para, ln in lines:
            for i, w in enumerate(ln):
                if not re.fullmatch(r'[a-wyz]+', w): continue
                fr, sg = split(w)
                if sg is None: continue
                S[sg] += 1; prev = ln[i - 1] if i else None
                F[row_of(prev, i == 0, para)][fr] += 1
    signs = [s for s, _ in sorted(S.items(), key=lambda x: (-x[1], x[0]))]
    if len(signs) < len(props): raise SystemExit(f'only {len(signs)} signs for {len(props)} properties')
    leaf1 = dict(zip(props, signs)); leaf2 = {}
    for r in ('para', 'line', 'y', 'n', 'r', 'l', 'other'):
        n = sum(F[r].values()); left = {f: c / n for f, c in F[r].items()}; row = {}
        for c, p in sorted(cells(kind), key=lambda x: (-x[1], x[0])):
            f = max(sorted(left), key=lambda f: left[f]); row[c] = f; left[f] -= p
        leaf2[r] = row
    return leaf1, leaf2
def write(L, content, leaf1, leaf2, kind, double, rng):
    """one pass, in order: one roll, one front, one sign a vord"""
    P, said = [], []
    for (f, lines), items in zip(L, content):
        pg, sg, it = [], [], iter(items)
        for para, ln in lines:
            out, so, prev, pf = [], [], None, None
            for i in range(len(ln)):
                prop = next(it); d = (rng.randint(1, 6), rng.randint(1, 6))
                if d[0] == d[1] and d[0] <= double and pf is not None: fr = pf   # double = 0 never, 3 low doubles, 6 every double
                else: fr = leaf2[row_of(prev, i == 0, para)][{'S6': (d[0],), 'S11': (sum(d),), 'P36': d}[kind]]
                w = fr + leaf1[prop]; out.append(w); so.append(prop); prev, pf = w, fr
            pg.append(out); sg.append(so)
        P.append(pg); said.append(sg)
    return P, said
def readback(P, said, leaf1):
    back = {v: k for k, v in leaf1.items()}; ok = n = 0
    for pg, sg in zip(P, said):
        for ln, sl in zip(pg, sg):
            for w, s in zip(ln, sl): n += 1; ok += back.get(split(w)[1]) == s
    return ok, n
def said_pages(fn):
    """property stream page by page from an exported .said.txt (two-in-one vords split)"""
    P = []
    for ln in open(BD + fn, encoding='utf-8', errors='replace'):
        if re.match(r'== page \d+', ln): P.append([]); continue
        if P and '/' in ln: P[-1] += [y.strip() for x in ln.lstrip('= ').split(' | ') for y in x.split(' + ') if y.strip()]
    return P
def content_for(L, src):
    """one content page to a written page; if it runs out, go on with the following content pages"""
    out = []
    for i, (f, lines) in enumerate(L):
        need = sum(len(l) for _, l in lines); it, j = [], i
        while len(it) < need: it += src[j % len(src)]; j += 1
        out.append(it[:need])
    return out
def halves_B():
    b = [re.match(r'== page \d+ \| source: (\S+)', l).group(1) for l in open(BD + 'T41__build_kab_0.txt') if l.startswith('== page')]
    a = [re.match(r'== page \d+ \| source: (\S+)', l).group(1) for l in open(BD + 'T41__build_kba_0.txt') if l.startswith('== page')]
    return sorted([f for f in a if f != 'f66r'], key=fkey), sorted([f for f in b if f != 'f66r'], key=fkey)
def props_of(srcs):
    c = collections.Counter(x for s in srcs for pg in s for x in pg); return [p for p, _ in sorted(c.items(), key=lambda x: (-x[1], x[0]))]
def cost(leaf1, leaf2):
    return dict(list_lines=len(leaf1), front_rows=len(leaf2), front_cells=sum(len(r) for r in leaf2.values()), total_cells=len(leaf1) + sum(len(r) for r in leaf2.values()), different_fronts=len({f for r in leaf2.values() for f in r.values()}))
