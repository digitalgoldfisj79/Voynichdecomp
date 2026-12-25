"""T16-c wording bound: anything vord-specific in the gap after a vord beyond its first glyph?  Usage: python3 -I s109_beyond_first_glyph.py OUTJSON"""
import sys
OUTE = sys.argv[1]; sys.argv = ['s103', '/dev/null']; src = open('scripts/s103_lean_bounds.py').read().split("res = {}; rng = np.random.default_rng(505)")[0].replace("OUTB = sys.argv[1]; ", ""); exec(src)
res = {}; rng = np.random.default_rng(909)
def strip(Lz, k=0):
    """remove inverse-variance weighted first-glyph class means from component k (0 after, 1 before); classes with one vord are dropped"""
    g = collections.defaultdict(list); [g[ROLE[w]['first_1']].append(w) for w in Lz]; out = {}
    for ws in g.values():
        if len(ws) < 2: continue
        wt = np.array([1 / Lz[w][2 + k] for w in ws]); m = float((wt * np.array([Lz[w][k] for w in ws])).sum() / wt.sum())
        for w in ws: t = list(Lz[w]); t[k] -= m; out[w] = tuple(t)
    return out
def within(Lz, k=0):
    S = strip(Lz, k); ws = sorted(S); y = np.array([S[w][k] for w in ws]); wt = 1 / np.array([S[w][2 + k] for w in ws]); wt /= wt.sum(); return float((wt * y * y).sum()), len(ws)
F2, F3, FA = Fit([x for x in ALL if x['H'] == '2']), Fit([x for x in ALL if x['H'] == '3']), Fit(ALL, m=20); L2, L3, LA = F2.leans(), F3.leans(), FA.leans()
for nm, k, comp in (('gap after', 0, AFT), ('gap before', 1, BEF)):
    a = agree(strip(L2, k), strip(L3, k), comp, None, nperm=5000, seed=41); raw = agree(L2, L3, comp, None, nperm=5000, seed=41); v, n = within(LA, k); v0 = np.array([within(FA.leans(FA.synth(rng)), k)[0] for _ in range(200)])
    res[nm] = dict(across_hands_as_is={q: raw[q] for q in ('vords', 'rho', 'z', 'reading')}, across_hands_first_glyph_means_removed={q: a[q] for q in ('vords', 'rho', 'shared_sd', 'z', 'reading')},
                   pooled_spread_within_first_glyph_classes=dict(vords=n, excess_sd=round(math.sqrt(max(0.0, v - float(v0.mean()))), 4), z=round((v - float(v0.mean())) / float(v0.std()), 1))); print(nm, res[nm])
# the same with the first TWO glyphs removed, gap after only
def strip2(Lz):
    g = collections.defaultdict(list); [g[ROLE[w]['first_2']].append(w) for w in Lz]; out = {}
    for ws in g.values():
        if len(ws) < 2: continue
        wt = np.array([1 / Lz[w][2] for w in ws]); m = float((wt * np.array([Lz[w][0] for w in ws])).sum() / wt.sum())
        for w in ws: t = list(Lz[w]); t[0] -= m; out[w] = tuple(t)
    return out
a2 = agree(strip2(L2), strip2(L3), AFT, None, nperm=5000, seed=42); res['gap after, first two glyphs removed, across hands'] = {q: a2[q] for q in ('vords', 'rho', 'shared_sd', 'z', 'reading')}; print('first two removed', res['gap after, first two glyphs removed, across hands'])
json.dump(res, open(OUTE, 'w'), indent=1)
