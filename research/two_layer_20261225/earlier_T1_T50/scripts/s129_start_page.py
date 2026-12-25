"""T20: does the start of a vord change with the page?  Start = everything before tall sign / bench / leader / value under Notation One's reading rule.
Read-out A: information between start class and page inside groups sharing (what follows the start, place in line); excess over starts dealt again inside each group.
Read-out B: the same between start class and side inside groups sharing (leaf, what follows the start).   Variants A2 (+ last glyph before), B2 (coarse follower).
Usage: python3 -I s129_start_page.py dev|heldout|power|real [OUTJSON]"""
import sys, re, json, math, pickle, random, collections, numpy as np
MODE = sys.argv[1]; OUT = sys.argv[2] if len(sys.argv) > 2 else f'work/s129_{MODE}.json'; NPERM = 300
TD = '''
import math as _m, random as _r, re as _re
_Z = {}
def tdraw(c):
    ks = list(c)
    if not TAU: return rng.choices(ks, [c[k] for k in ks])[0]
    u = pi if TUNIT == 'page' else int(_re.match(r'f(\\d+)', REAL[pi][0]).group(1)); w = []
    for k in ks:
        if (u, k) not in _Z: _Z[(u, k)] = _r.Random(f'{ZSEED}|{u}|{k}').gauss(0, 1)
        w.append(c[k] * _m.exp(TAU * _Z[(u, k)]))
    return rng.choices(ks, w)[0]
'''
def load(seed, tau=0.0, unit='page', zseed=0, full=True):
    src = open('scripts/s123_notation_one.py').read().split("\nif __name__ == '__main__':")[0]
    if not full: src = src.split("\n# ------------------------------------------------------------------ content")[0]
    a = "        if sum(c.values()) >= MINC: return draw(c)\n"; b = "def dress(pos, prev, x):\n"; assert a in src and b in src; src = src.replace(a, a.replace('draw(c)', 'tdraw(c)')).replace(b, TD + b)
    keep = sys.argv; sys.argv = ['s123', str(seed), '/dev/null', '4', '1', '8', 'mod', '3']; ns = {'__name__': 'T20', 'TAU': tau, 'TUNIT': unit, 'ZSEED': zseed}; exec(compile(src, 's123_tilt', 'exec'), ns); sys.argv = keep; return ns
UNIT = re.compile(r'c[ktpf]h|ch|sh|[a-z]'); U = lambda w: UNIT.findall(w); TALL = {'p': 't', 'f': 'k'}
def cls(D): return '-' if not D else D if D in ('d', 'o', 'qo', 'y', 's') else 'b' if U(D)[0] in ('ch', 'sh') else 'x'
def pc(g): return g if g in ('y', 'n', 'l', 'r', 'o', 's', 'm', 'd', '^') else 'x'
def toks(pages, P):
    """pages: [(folio name, [(first line of paragraph?, [vords])])] -> one row per vord read by the rule"""
    R = []
    for i, (name, lines) in enumerate(pages):
        leaf = int(re.match(r'f(\d+)', name).group(1))
        for pfl, ws in lines:
            n = len(ws); prev = '^'
            for j, w in enumerate(ws):
                if not re.fullmatch(r'[a-z]+', w): prev = '^'; continue
                pf = pfl and j == 0; p = P(w, pf); u = U(w)
                if p is not None:
                    g = TALL.get(p['G'], p['G']); x = ('G' + g) if g else 'B' if p['B'] else 'E' + U(p['L'] + p['E'])[0]
                    R.append((i, leaf, cls(p['D']), x, 'pf' if pf else 'lf' if j == 0 else 'll' if j == n - 1 else 'in', pc(prev), u[0], x[0]))
                prev = u[-1]
    return R
def code(*cols):
    out = np.zeros(len(cols[0]), dtype=np.int64)
    for c in cols: d = {}; a = np.array([d.setdefault(v, len(d)) for v in c], dtype=np.int64); out = out * (len(d) + 1) + a
    return np.unique(out, return_inverse=True)[1]
def H(*cols):
    k = cols[0].astype(np.int64)
    for c in cols[1:]: k = k * (int(c.max()) + 1) + c
    p = np.unique(k, return_counts=True)[1] / len(k); return -float((p * np.log2(p)).sum())
def cmi(C, S, P, rs, nperm=NPERM):
    base = H(S, C) - H(S) + H(S, P); real = base - H(S, P, C); o1 = np.argsort(S, kind='stable'); nl = []
    for _ in range(nperm): Cp = np.empty_like(C); Cp[o1] = C[np.lexsort((rs.random(len(C)), S))]; nl.append(base - H(S, P, Cp))
    m, sd = float(np.mean(nl)), float(np.std(nl, ddof=1)); return dict(excess=round(real - m, 4), null_sd=round(sd, 4), z=round((real - m) / sd, 1), p=(1 + sum(x >= real for x in nl)) / (nperm + 1))
def readouts(R, rs, which=('A', 'A2', 'B', 'B2', 'start', 'first', 'follows')):
    pg = code([r[0] for r in R]); C = code([r[2] for r in R]); one = np.zeros(len(R), dtype=np.int64); o = {}
    two = {l for l, c in collections.Counter(l for l in {(r[1], r[0]) for r in R} for l in [l[0]]).items() if c == 2}; m = np.array([r[1] in two for r in R]); Rm = [r for r in R if r[1] in two]
    S = dict(A=lambda: (C, code([r[3] for r in R], [r[4] for r in R]), pg), A2=lambda: (C, code([r[3] for r in R], [r[4] for r in R], [r[5] for r in R]), pg), B=lambda: (C[m], code([r[1] for r in Rm], [r[3] for r in Rm]), pg[m]), B2=lambda: (C[m], code([r[1] for r in Rm], [r[7] for r in Rm]), pg[m]),
             start=lambda: (C, one, pg), first=lambda: (code([r[6] for r in R]), one, pg), follows=lambda: (code([r[3] for r in R]), one, pg))
    for k in which: o[k] = cmi(*S[k](), rs)
    o['n'] = len(R); o['n_two_sided'] = int(m.sum()); o['leaves_two_sided'] = len(two); return o
def built_pages(ns): return [(ns['REAL'][i][0], [(ln['pf'], ln['vords']) for ln in pg['lines']]) for i, pg in enumerate(ns['BUILT'])]
def show(tag, o): print(f"{tag:34s} n {o['n']:5d} | " + ' | '.join(f"{k} {o[k]['excess']:+.4f} z {o[k]['z']:+5.1f}" for k in o if isinstance(o[k], dict)), flush=True)
res = {}
if MODE in ('dev', 'heldout'):
    seeds = (20261222, 1, 2) if MODE == 'dev' else (3, 4); idx = {20261222: 0, 1: 1, 2: 2, 3: 3, 4: 4}
    for s in seeds:
        for tau, unit in ((0, 'page'), (0.25, 'page'), (0.5, 'page'), (1.0, 'page'), (0.5, 'leaf'), (1.0, 'leaf')):
            ns = load(s, tau, unit, zseed=(7000 if MODE == 'dev' else 9000) + s)
            if not tau: assert ns['BUILT'] == pickle.load(open(f'work/T19_build_late3_{idx[s]}.pkl', 'rb'))['BUILT'], 'negative differs from the saved corrected build'
            R = toks(built_pages(ns), ns['parse_key']); tag = f"seed {s} {'negative' if not tau else unit + ' taste ' + str(tau)}"; res[tag] = readouts(R, np.random.default_rng(20261300 + s)); show(tag, res[tag])
def vms_rows():
    ns = load(20261222, full=False); return toks([(f, [(ln['pf'], ln['words']) for ln in pg]) for f, pg in ns['REAL']], ns['parse_lead'])
def naive(R, rs):
    """plain-glyph baseline: first glyph unit against page inside place-in-line groups, and against side inside leaf groups"""
    pg = code([r[0] for r in R]); F = code([r[6] for r in R]); two = {l for l, c in collections.Counter(l for l, _ in {(r[1], r[0]) for r in R}).items() if c == 2}; m = np.array([r[1] in two for r in R]); Rm = [r for r in R if r[1] in two]
    cf = code([r[2] if r[2] != '-' else r[3] for r in R]); return dict(naive_A=cmi(F, code([r[4] for r in R]), pg, rs), naive_B=cmi(F[m], code([r[1] for r in Rm]), pg[m], rs), coarse_first=cmi(cf, np.zeros(len(R), dtype=np.int64), pg, rs))
def plant(R, tau, unit, rg):
    """label-level planting on a text's own inventory: starts dealt again inside (follower, place) groups, then redrawn with a page's or leaf's own taste"""
    S = code([r[3] for r in R], [r[4] for r in R]); out = [None] * len(R); Z = {}; byS = collections.defaultdict(list)
    for i, s_ in enumerate(S): byS[s_].append(i)
    for s_, ii in byS.items():
        q = collections.Counter(R[i][2] for i in ii); ks = sorted(q)
        for i in ii:
            u = R[i][0] if unit == 'page' else R[i][1]; w = np.array([q[k] * math.exp(tau * Z.setdefault((u, k), rg.normal())) for k in ks]); out[i] = ks[rg.choice(len(ks), p=w / w.sum())]
    return [(r[0], r[1], c) + r[3:] for r, c in zip(R, out)]
if MODE == 'power':
    R = vms_rows(); rg = np.random.default_rng(20261400); ND = 20
    for tau, unit in ((0.0, 'page'), (0.25, 'page'), (0.35, 'page'), (0.5, 'page'), (0.75, 'page'), (0.5, 'leaf'), (0.75, 'leaf')):
        rows = []
        for d in range(ND):
            Rp = plant(R, tau, unit, rg); o = readouts(Rp, np.random.default_rng(20261500 + d), which=('A', 'A2', 'B')); cf = naive(Rp, np.random.default_rng(20261600 + d))['coarse_first'] if d < 5 else None; rows.append((o['A']['z'], o['B']['z'], o['A']['excess'], o['B']['excess'], cf['excess'] if cf else None, o['A2']['z']))
        cfm = [x[4] for x in rows if x[4] is not None]; res[f'{unit} taste {tau}'] = dict(draws=ND, A_found=sum(x[0] >= 3 for x in rows) / ND, A_and_A2_found=sum(x[0] >= 3 and x[5] >= 3 for x in rows) / ND, B_found=sum(x[1] >= 3 for x in rows) / ND, A_excess=round(float(np.mean([x[2] for x in rows])), 4), B_excess=round(float(np.mean([x[3] for x in rows])), 4), A_z=round(float(np.mean([x[0] for x in rows])), 1), B_z=round(float(np.mean([x[1] for x in rows])), 1), coarse_first_glyph_page_link=round(float(np.mean(cfm)), 4))
        print(f'{unit} taste {tau}', res[f'{unit} taste {tau}'], flush=True)
if MODE == 'real':
    R = vms_rows(); rs = np.random.default_rng(20261700); res['herbal A'] = readouts(R, rs); res['herbal A'].update(naive(R, rs)); show('herbal A', res['herbal A']); print({k: res['herbal A'][k] for k in ('naive_A', 'naive_B', 'coarse_first', 'n', 'n_two_sided', 'leaves_two_sided')})
    C = collections.Counter(r[2] for r in R); res['start_class_shares'] = {k: round(v / len(R), 4) for k, v in C.most_common()}; print(res['start_class_shares'])
    ns = load(20261222); Rb = toks(built_pages(ns), ns['parse_key']); res['built negative, same call'] = naive(Rb, np.random.default_rng(20261701)); print('built negative naive', res['built negative, same call'])
json.dump(res, open(OUT, 'w'), indent=1)
