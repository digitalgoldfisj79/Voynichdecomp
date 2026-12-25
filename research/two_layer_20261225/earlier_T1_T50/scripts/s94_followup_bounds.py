"""T14-b bounds: the F2 regression on certain-marked breaks and by hand; ch- minus a- after -y against the other last glyphs; scale figures.  Usage: python3 -I s94_followup_bounds.py OUTJSON"""
import sys, json
OUTB = sys.argv[1]; sys.argv = ['s93', '/dev/null']; src = open('scripts/s93_ink_followups.py').read().split("# ---------------- F1")[0].replace("OUT = sys.argv[1]; src", "src"); exec(src)
code = open('scripts/s93_ink_followups.py').read(); exec(code[code.index("def f1(P, G=GL):") - 0:code.index("rng = np.random.default_rng(41)")].replace("G=GL", "G=('r',)")); exec(code[code.index("CL = ('a', 'o'"):code.index("names, Xm = design(S)")])
res = {}; rng = np.random.default_rng(43)
def reg(P, tag):
    names, Xm = design(P); y = np.array([x['E4'] for x in P]); pg = sorted({x['f'] for x in P}); pid = np.array([pg.index(x['f']) for x in P]); A = [Xm[pid == p].T @ Xm[pid == p] for p in range(len(pg))]; b = [Xm[pid == p].T @ y[pid == p] for p in range(len(pg))]
    fit = lambda w: np.linalg.solve(sum(w[p] * A[p] for p in range(len(pg))) + 1e-6 * np.eye(Xm.shape[1]), sum(w[p] * b[p] for p in range(len(pg)))); beta = fit(np.ones(len(pg))); boot = np.array([fit(np.bincount(rng.integers(0, len(pg), len(pg)), minlength=len(pg)).astype(float)) for _ in range(300)]); ix = {n: i for i, n in enumerate(names)}
    q = lambda *k: [round(float(beta[ix[k]]), 3), round(float(boot[:, ix[k]].std()), 3)] if k in ix else None; oa = boot[:, ix[('Rfirst', 'o')]] - boot[:, ix[('Rfirst', 'a')]]
    res[tag] = dict(breaks=len(P), before_a=q('Rfirst', 'a'), after_a=q('Lfirst', 'a'), before_o=q('Rfirst', 'o'), o_minus_a=[round(float(beta[ix[('Rfirst', 'o')]] - beta[ix[('Rfirst', 'a')]]), 3), round(float(oa.std()), 3)], left_count={str(n): q('Llen', n) for n in (1, 2, 3, 5, 6, 7)}, right_count={str(n): q('Rlen', n) for n in (1, 2, 3, 5, 6, 7)}); print(tag, res[tag])
reg(S, 'all breaks'); reg([x for x in S if x['mark'] == 1], 'marked certain only'); reg([x for x in S if x['H'] == '2'], 'hand 2'); reg([x for x in S if x['H'] == '3'], 'hand 3')
def dy(P):
    m = lambda g, c: [x['E4'] for x in P if x['lg'] == g and x['fg'] == c]; a, c = m('y', 'a'), m('y', 'ch')
    if len(a) < 5 or len(c) < 5: return None
    n = w = 0
    for g in ('r', 's', 'n', 'l', 'd'):
        u, v = m(g, 'a'), m(g, 'ch')
        if len(u) >= 3 and len(v) >= 3: n += len(u) * (np.median(v) - np.median(u)); w += len(u)
    return np.median(c) - np.median(a), n / w
by = collections.defaultdict(list); [by[x['f']].append(x) for x in S if x['fg'] in ('a', 'ch')]; d = dy([x for v in by.values() for x in v]); bs = [dy([x for j in rng.integers(0, len(pgs), len(pgs)) for x in by[pgs[j]]]) for _ in range(500)]; bs = np.array([b for b in bs if b])
res['ch- minus a- after -y against after r, s, n, l, d'] = dict(after_y=round(float(d[0]), 3), se_y=round(float(bs[:, 0].std()), 3), after_others=round(float(d[1]), 3), se_others=round(float(bs[:, 1].std()), 3), difference=round(float(d[1] - d[0]), 3), se=round(float((bs[:, 1] - bs[:, 0]).std()), 3), ratio=round(float((d[1] - d[0]) / (bs[:, 1] - bs[:, 0]).std()), 1), n_a_after_y=len(pick(S, 'y', 'a'))); print(res['ch- minus a- after -y against after r, s, n, l, d'])
med = lambda s: round(float(np.median([x['E4'] for x in s])), 3); res['scale (ink, primary pages)'] = dict(plain_all=med([x for x in S if x['mark'] == 1]), doubtful_all=med([x for x in S if x['mark'] == 2]), a_after_r=med(pick(S, 'r', 'a')), a_after_r_certain=med([x for x in pick(S, 'r', 'a') if x['mark'] == 1]), l_after_y=[len(pick(S, 'y', 'l')), med(pick(S, 'y', 'l'))], q_after_y=[len(pick(S, 'y', 'q')), med(pick(S, 'y', 'q'))]); print(res['scale (ink, primary pages)'])
json.dump(res, open(OUTB, 'w'), indent=1)
