"""T11: what drives the A/B gap in the join?  ZL3b paragraph loci, glyph units, joins across doubtful spaces not counted.
Checks: (1) refit one language's contact table to the other's margins (iterative proportional fitting); (2) leave out joins between near-repeats;
(3) leave out joins touching one- and two-glyph vords; (4) information by first-glyph column.   Usage: python3 -I s74_drivers.py OUTJSON"""
import sys, json, re, math, collections, csv, os
OUT = sys.argv[1]
src = open('scripts/s71_by_hand.py').read().split("\nCELLS = ")[0]; sys.argv = ['s71', '/dev/null', '0']; ns = {'__name__': 'H'}; exec(compile(src, 's71_head', 'exec'), ns)
np, arrays, gl, parse, joins = (ns[k] for k in ('np', 'arrays', 'gl', 'parse', 'joins')); PS, hdr = parse('skipped'); os.makedirs('out/drivers', exist_ok=True)
sel = lambda **w: [f for f in PS if all(hdr.get(f, {}).get('$' + k) == v for k, v in w.items())]
LANG = {'A (hand 1)': sel(L='A', H='1'), 'B (hands 2 and 3)': sel(L='B', H='2') + sel(L='B', H='3'), 'B, hand 2': sel(L='B', H='2'), 'B, hand 3': sel(L='B', H='3')}
def ed(a, b, cap=3):
    if abs(len(a) - len(b)) >= cap: return cap
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, y in enumerate(b, 1): cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y))
        prev = cur
    return min(prev[-1], cap)
def transform(pages, mode):
    out = []
    for p in pages:
        np_ = []
        for ln in p:
            new = []; last = None
            for w in ln:
                real = not w.startswith('?'); u = gl(w) if real else None
                if real and last is not None:
                    if mode == 'no near-repeats' and ed(last, u) <= 2: new.append('?r')
                    elif mode == 'no exact repeats' and last == u: new.append('?r')
                    elif mode == 'no short vords' and (len(u) <= 2 or len(last) <= 2): new.append('?s')
                new.append(w); last = u if real else None
            np_.append(new)
        out.append(np_)
    return out
def pairs(pages):
    C = collections.Counter()
    for p in pages:
        for ln in p:
            last = None
            for w in ln:
                if w.startswith('?'): last = None; continue
                u = gl(w)
                if last is not None: C[(last[-1], u[0])] += 1
                last = u
    return C
def info(T): n = T.sum(); r = T.sum(1, keepdims=True); c = T.sum(0, keepdims=True); m = T > 0; return float((T[m] / n * np.log2(T[m] * n / (r @ c)[m])).sum())
def ipf(T, r, c, it=500):
    X = T.copy()
    for _ in range(it): X *= (r / X.sum(1))[:, None]; X *= (c / X.sum(0))[None, :]
    return X
res = {}; tabs = {}
for nm, fs in LANG.items():
    pg = [PS[f] for f in fs]; res[nm] = dict(pages=len(fs)); tabs[nm] = pairs(pg)
    for mode in ('as written', 'no exact repeats', 'no near-repeats', 'no short vords'):
        D = arrays(transform(pg, mode), gl); j = joins(D, 20271000, 200); res[nm][mode] = dict(join=round(j['join 1'], 4), pairs=j['pairs'])
    print(nm, {k: v for k, v in res[nm].items()}, flush=True)
a, b = 'A (hand 1)', 'B (hands 2 and 3)'; gap = res[b]['as written']['join'] - res[a]['as written']['join']
for mode in ('no exact repeats', 'no near-repeats', 'no short vords'):
    g2 = res[b][mode]['join'] - res[a][mode]['join']; res[f'gap closed by {mode}'] = round(1 - g2 / gap, 3); print(f"{mode}: A {res[a][mode]['join']:.3f} B {res[b][mode]['join']:.3f} | gap {g2:+.3f} against {gap:+.3f} as written | closed {100 * (1 - g2 / gap):.0f}% | pairs kept A {res[a][mode]['pairs']}/{res[a]['as written']['pairs']} B {res[b][mode]['pairs']}/{res[b]['as written']['pairs']}")
rows = sorted({k[0] for t in (tabs[a], tabs[b]) for k, v in t.items()}, key=lambda x: -(sum(v for k, v in tabs[b].items() if k[0] == x))); cols = sorted({k[1] for t in (tabs[a], tabs[b]) for k, v in t.items()}, key=lambda x: -(sum(v for k, v in tabs[b].items() if k[1] == x)))
keepr = [x for x in rows if all(sum(v for k, v in tabs[l].items() if k[0] == x) >= 20 for l in (a, b))]; keepc = [x for x in cols if all(sum(v for k, v in tabs[l].items() if k[1] == x) >= 20 for l in (a, b))]
def table(t):
    T = np.full((len(keepr) + 1, len(keepc) + 1), 0.5)
    for (x, y), v in t.items(): T[keepr.index(x) if x in keepr else len(keepr), keepc.index(y) if y in keepc else len(keepc)] += v
    return T
TA, TB = table(tabs[a]), table(tabs[b]); iA, iB = info(TA), info(TB); AatB = info(ipf(TA, TB.sum(1), TB.sum(0))); BatA = info(ipf(TB, TA.sum(1), TA.sum(0)))
res['ipf'] = dict(A=round(iA, 4), B=round(iB, 4), A_preferences_at_B_margins=round(AatB, 4), B_preferences_at_A_margins=round(BatA, 4), gap_raw=round(iB - iA, 4), closed_by_giving_A_Bs_margins=round((AatB - iA) / (iB - iA), 3), closed_by_giving_B_As_margins=round((iB - BatA) / (iB - iA), 3), rows=keepr + ['other'], cols=keepc + ['other'])
print('contact table information (raw bits, pooled table): A', round(iA, 4), 'B', round(iB, 4), '| A preferences at B margins', round(AatB, 4), '| B preferences at A margins', round(BatA, 4), '| share of gap closed: A given B margins', res['ipf']['closed_by_giving_A_Bs_margins'], '; B given A margins', res['ipf']['closed_by_giving_B_As_margins'])
def contrib(T): n = T.sum(); r = T.sum(1, keepdims=True); c = T.sum(0, keepdims=True); return T / n * np.log2(T * n / (r @ c))
cA, cB = contrib(TA), contrib(TB); colA, colB = cA.sum(0), cB.sum(0); names = keepc + ['other']; res['columns'] = {names[j]: dict(A=round(float(colA[j]), 4), B=round(float(colB[j]), 4), share_A=round(float(TA.sum(0)[j] / TA.sum()), 3), share_B=round(float(TB.sum(0)[j] / TB.sum()), 3)) for j in range(len(names))}
print('by first glyph (bits in A, bits in B, share of vord starts in A, in B):'); [print(f"   {names[j]:6s} {colA[j]:+.4f} {colB[j]:+.4f} | {100 * TA.sum(0)[j] / TA.sum():5.1f}% {100 * TB.sum(0)[j] / TB.sum():5.1f}%") for j in np.argsort(-(colB - colA))]
rn = keepr + ['other']; cells = sorted(((float(cB[i, j]), rn[i], names[j], float(TB[i, j]), float(TB[i, j] / (TB.sum(1)[i] * TB.sum(0)[j] / TB.sum())), float(TA[i, j] / (TA.sum(1)[i] * TA.sum(0)[j] / TA.sum())), float(cA[i, j])) for i in range(len(rn)) for j in range(len(names))), reverse=True)
print('largest contacts in B (after, first glyph, count in B, ratio to chance in B, ratio in A, bits B, bits A):'); [print(f"   after -{r_:4s} {c_:5s} {int(n):5d} x{rb:4.2f} (A x{ra:4.2f}) {bb:+.4f} ({ba:+.4f})") for bb, r_, c_, n, rb, ra, ba in cells[:14]]
with open('out/drivers/T11_contact_cells.csv', 'w', newline='') as fh:
    w = csv.writer(fh); w.writerow(['after last glyph', 'first glyph', 'count in B', 'ratio to chance in B', 'ratio to chance in A', 'bits in B', 'bits in A']); [w.writerow([r_, c_, int(n), round(rb, 3), round(ra, 3), round(bb, 5), round(ba, 5)]) for bb, r_, c_, n, rb, ra, ba in cells]
res['top_cells'] = [dict(after=r_, first=c_, n_B=int(n), ratio_B=round(rb, 3), ratio_A=round(ra, 3), bits_B=round(bb, 5), bits_A=round(ba, 5)) for bb, r_, c_, n, rb, ra, ba in cells[:20]]; json.dump(res, open(OUT, 'w'), indent=1)
