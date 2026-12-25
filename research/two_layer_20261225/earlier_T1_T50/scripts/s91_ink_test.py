"""T14 Phase 2: ink clearance before a- and before o- after the same last glyph, language B hands 2 and 3.
Reading = E4 of s87 (letter-body band, cleaned), in page letter widths.  Joined to the key only here.
compare(): D = median of the comparison minus median of the breaks under test; tail = share under the hand's own tenth percentile of plain breaks outside the test
contacts; SEs from resampling pages.  NARROW if (D >= 0.15 and D >= 3 SE) or (tail ratio >= 2 and tail difference >= 3 SE); WIDER if D <= -0.15 and D <= -3 SE;
ORDINARY if |D| + 2 SE < 0.15 and tail ratio < 1.5; otherwise INCONCLUSIVE.
Usage: python3 -I s91_ink_test.py OUTJSON"""
import sys, csv, json, pickle, os, collections
import numpy as np
OUT = sys.argv[1]; K = pickle.load(open('work/T14_key.pkl', 'rb')); PG = json.load(open('work/T14_pages_scale.json')); FIVE = {'f79v', 'f81r', 'f82v', 'f106r', 'f107v'}
usable = {f for f, p in PG.items() if p['cw'] >= 13 and p.get('gaps')}; PRIMARY = usable - FIVE
def load(p): return {int(r['id']): {k: float(v) for k, v in r.items() if k != 'id'} for r in csv.DictReader(open(p))}
R = load('work/T14_ink_v2.csv'); TH = {o: load(f'work/T14_ink_th{o}.csv') for o in (-8, 8)}
X = []
for i, k in K.items():
    if k['f'] not in usable: continue
    cw = PG[k['f']]['cw']; r = R[i]; g = lambda s, v: s[i][v + '_gap'] / cw
    if r['E4_gap'] != r['E4_gap']: continue
    M = k['box_page']; X.append(dict(id=i, **k, E4=g(R, 'E4'), E5=g(R, 'E5'), E1=g(R, 'E1'), thm=g(TH[-8], 'E4'), thp=g(TH[8], 'E4'), left=r['E4_left'], right=r['E4_right'], cw=cw))
geo = {int(r['id']): (float(r['lx1']), float(r['rx0'])) for r in csv.DictReader(open('work/T14_manifest_blind.csv'))}
for x in X: lx1, rx0 = geo[x['id']]; x['offR'] = (rx0 - x['right']) / x['cw']; x['offL'] = (x['left'] + 1 - lx1) / x['cw']      # box gap - ink gap = offR + offL
test = lambda x: x['lg'] in ('r', 's') and x['fg'] in ('a', 'o'); P10 = {}
for v in ('E4', 'E5', 'E1', 'thm', 'thp'): P10[v] = {h: float(np.quantile([x[v] for x in X if x['H'] == h and x['mark'] == 1 and not test(x)], .10)) for h in ('2', '3')}
def compare(c, m, v='E4', seed=0, B=1000, off=None):
    rng = np.random.default_rng(seed); pages = sorted({x['f'] for x in c} | {x['f'] for x in m}); pi = {f: i for i, f in enumerate(pages)}
    def arr(s): return np.array([pi[x['f']] for x in s]), np.array([x[v] for x in s], float), np.array([x[v] < P10[v][x['H']] for x in s], float)
    cp, cv, ct = arr(c); mp, mv, mt = arr(m); D = float(np.median(mv) - np.median(cv)); Tc, Tm = float(ct.mean()), float(mt.mean()); ci = [np.where(cp == i)[0] for i in range(len(pages))]; mi = [np.where(mp == i)[0] for i in range(len(pages))]; ds, ts = [], []
    for _ in range(B):
        pk = rng.integers(0, len(pages), len(pages)); a = np.concatenate([ci[i] for i in pk]); b = np.concatenate([mi[i] for i in pk])
        if len(a) < 5 or len(b) < 5: continue
        ds.append(np.median(mv[b]) - np.median(cv[a])); ts.append(ct[a].mean() - mt[b].mean())
    sD, sT = float(np.std(ds)), float(np.std(ts)); ratio = Tc / Tm if Tm > 0 else float('inf'); med = D >= 0.15 and D >= 3 * sD; tail = ratio >= 2 and Tc - Tm >= 3 * sT; wide = D <= -0.15 and D <= -3 * sD
    read = 'NARROW' if med or tail else 'WIDER' if wide else 'ORDINARY' if abs(D) + 2 * sD < 0.15 and ratio < 1.5 else 'INCONCLUSIVE'
    return dict(n_c=len(c), n_m=len(m), pages=len(pages), median_c=round(float(np.median(cv)), 3), median_m=round(float(np.median(mv)), 3), D=round(D, 3), se_D=round(sD, 3), D_over_se=round(D / sD, 1) if sD else None, tail_c=round(Tc, 4), tail_m=round(Tm, 4), tail_ratio=round(ratio, 2), tail_over_se=round((Tc - Tm) / sT, 1) if sT else None, route=('median' if med else '') + ('+tail' if tail else ''), reading=read)
def show(n, r): print(f"  {n:64s} n {r['n_c']:4d} vs {r['n_m']:4d} | {r['median_c']:.2f} vs {r['median_m']:.2f}  D {r['D']:+.3f} (SE {r['se_D']:.3f}, {r['D_over_se']}) | tail {100 * r['tail_c']:.1f}% vs {100 * r['tail_m']:.1f}% (x{r['tail_ratio']}, {r['tail_over_se']}) | {r['reading']} {r['route']}")
def pick(S, lg, fg, vords=None): return [x for x in S if x['lg'] == lg and (x['R'] in vords if vords else x['fg'] == fg)]
if __name__ == '__main__':
    res = {'pages': dict(usable=len(usable), primary=len(PRIMARY), five=sorted(FIVE), left_out_small=sorted(f for f, p in PG.items() if p['cw'] < 13)), 'tenth percentile of plain breaks': P10['E4']}; print(res)
    S = [x for x in X if x['f'] in PRIMARY]; plain = [x for x in S if x['mark'] == 1 and not test(x)]; res['plain breaks outside the test contacts'] = dict(n=len(plain), median=round(float(np.median([x['E4'] for x in plain])), 3)); print('  plain breaks', res['plain breaks outside the test contacts'])
    ra, ro = pick(S, 'r', 'a'), pick(S, 'r', 'o'); res['1 PRIMARY a after -r against o after -r'] = compare(ra, ro, seed=1); show('1 PRIMARY a after -r against o after -r', res['1 PRIMARY a after -r against o after -r'])
    sa, so = pick(S, 's', 'a'), pick(S, 's', 'o'); res['2 a after -s against o after -s'] = compare(sa, so, seed=2); show('2 a after -s against o after -s', res['2 a after -s against o after -s'])
    F = [x for x in X if x['f'] in FIVE]; res['1 on the five December folia (ink partly seen before)'] = compare(pick(F, 'r', 'a'), pick(F, 'r', 'o'), seed=3); show('1 on the five December folia', res['1 on the five December folia (ink partly seen before)'])
    res['1 on all usable pages'] = compare(pick(X, 'r', 'a'), pick(X, 'r', 'o'), seed=4); show('1 on all usable pages', res['1 on all usable pages'])
    print('bounds on test 1'); b = res['bounds'] = {}
    def add(n, c, m, v='E4', seed=5):
        if len(c) >= 15 and len(m) >= 15: b[n] = compare(c, m, v, seed); show(n, b[n])
        else: b[n] = dict(n_c=len(c), n_m=len(m), reading='TOO FEW'); print('  ', n, 'too few', len(c), len(m))
    add('minimal pairs: ar, al against or, ol', pick(S, 'r', None, ('ar', 'al')), pick(S, 'r', None, ('or', 'ol')))
    for h in '23': add(f'hand {h}', [x for x in ra if x['H'] == h], [x for x in ro if x['H'] == h]); add(f'hand {h}, minimal pairs', [x for x in pick(S, 'r', None, ('ar', 'al')) if x['H'] == h], [x for x in pick(S, 'r', None, ('or', 'ol')) if x['H'] == h])
    mid = lambda s: [x for x in s if x['i'] >= 2 and x['n'] - x['i'] >= 2]; add('line middles only', mid(ra), mid(ro)); add('marked certain only', [x for x in ra if x['mark'] == 1], [x for x in ro if x['mark'] == 1])
    for v, n in (('E5', 'widest-run version (E5)'), ('thm', 'threshold 8 darker'), ('thp', 'threshold 8 lighter'), ('E1', '12 December measure (E1), page letter widths')): add(n, ra, ro, v)
    pm = {f: np.median([x['E4'] for x in plain if x['f'] == f]) for f in PRIMARY if sum(x['f'] == f for x in plain) >= 10}
    for x in S: x['ctr'] = x['E4'] - pm.get(x['f'], np.nan)
    c, m = [x for x in ra if x['ctr'] == x['ctr']], [x for x in ro if x['ctr'] == x['ctr']]; P10['ctr'] = {h: float(np.quantile([x['ctr'] for x in plain if x['H'] == h and x['ctr'] == x['ctr']], .10)) for h in '23'}; add('page median taken off first', c, m, 'ctr')
    cl = collections.Counter(x['L'] for x in ra); ml = collections.Counter(x['L'] for x in ro); shared = [w for w in cl if cl[w] >= 5 and ml[w] >= 5]; num = lambda A, Bb: sum(min(sum(x['L'] == w for x in A), sum(x['L'] == w for x in Bb)) * (np.median([x['E4'] for x in Bb if x['L'] == w]) - np.median([x['E4'] for x in A if x['L'] == w])) for w in shared if any(x['L'] == w for x in A) and any(x['L'] == w for x in Bb)) / max(1, sum(min(sum(x['L'] == w for x in A), sum(x['L'] == w for x in Bb)) for w in shared))
    rng = np.random.default_rng(6); pgs = sorted(PRIMARY); A_ = collections.defaultdict(list); B_ = collections.defaultdict(list); [A_[x['f']].append(x) for x in ra if x['L'] in shared]; [B_[x['f']].append(x) for x in ro if x['L'] in shared]; dd = []
    for _ in range(400): pk = [pgs[j] for j in rng.integers(0, len(pgs), len(pgs))]; dd.append(num([x for f in pk for x in A_[f]], [x for f in pk for x in B_[f]]))
    d0 = num([x for x in ra if x['L'] in shared], [x for x in ro if x['L'] in shared]); b['same left-hand vord'] = dict(vords=shared, D=round(float(d0), 3), se_D=round(float(np.std(dd)), 3), D_over_se=round(float(d0 / np.std(dd)), 1)); print('   same left-hand vord', b['same left-hand vord'])
    # is it the vords that begin with a-, or the contact with -r and -s?
    print('a- against o- after the other last glyphs'); o = res['after other last glyphs'] = {}; other = [g for g in ('n', 'l', 'y', 'd', 'o', 'm', 'k', 't', 'e', 'ch', 'sh') if len(pick(S, g, 'a')) >= 20 and len(pick(S, g, 'o')) >= 20]
    for g in other: o[f'after -{g}'] = compare(pick(S, g, 'a'), pick(S, g, 'o'), seed=7); show(f'a after -{g} against o after -{g}', o[f'after -{g}'])
    def spec(P):
        by = {}
        for g in ['r'] + other:
            a = [x['E4'] for x in P if x['lg'] == g and x['fg'] == 'a']; q = [x['E4'] for x in P if x['lg'] == g and x['fg'] == 'o']
            if len(a) < 3 or len(q) < 3: return None
            by[g] = (np.median(q) - np.median(a), len(a))
        w = sum(by[g][1] for g in other); return by['r'][0], sum(by[g][0] * by[g][1] for g in other) / w
    if other:
        pp = collections.defaultdict(list); [pp[x['f']].append(x) for x in S if x['fg'] in ('a', 'o') and (x['lg'] == 'r' or x['lg'] in other)]; bs = []
        for _ in range(600):
            q = spec([x for j in rng.integers(0, len(pgs), len(pgs)) for x in pp[pgs[j]]])
            if q: bs.append(q)
        d = spec([x for f in pgs for x in pp[f]]); bs = np.array(bs); df = d[0] - d[1]; se = float((bs[:, 0] - bs[:, 1]).std()); so_ = float(bs[:, 1].std())
        res['specific to -r?'] = dict(D_after_r=round(float(d[0]), 3), D_after_others=round(float(d[1]), 3), se_others=round(so_, 3), others=other, difference=round(float(df), 3), se=round(se, 3), ratio=round(float(df / se), 1), reading='SPECIFIC' if df >= 0.15 and df >= 2 * se else 'GENERAL' if abs(df) + 2 * se < 0.15 else 'INCONCLUSIVE'); print('  ', res['specific to -r?'])
    # how much of the box difference is ink?  means are additive: box gap = ink gap + right-box offset + left-box offset
    mean = lambda s, k: float(np.mean([x[k] for x in s])); dec = {k: round(mean(ro, k) - mean(ra, k), 3) for k in ('box_page', 'E4', 'offR', 'offL')}; bb = []
    pa = collections.defaultdict(list); po = collections.defaultdict(list); [pa[x['f']].append(x) for x in ra]; [po[x['f']].append(x) for x in ro]
    for _ in range(600): pk = [pgs[j] for j in rng.integers(0, len(pgs), len(pgs))]; A = [x for f in pk for x in pa[f]]; Q = [x for f in pk for x in po[f]]; bb.append([mean(Q, k) - mean(A, k) for k in ('box_page', 'E4', 'offR', 'offL')])
    dec['se'] = [round(float(v), 3) for v in np.array(bb).std(0)]; dec['share of the box difference that is ink'] = round(dec['E4'] / dec['box_page'], 2); res['box difference split (means): box = ink + right box edge + left box edge'] = dec; print('  split', dec)
    # power: narrow every break of a same-size sample from the comparison set by a fixed amount
    pw = res['power: share of 60 draws read NARROW when every break is narrowed by this much (letter widths)'] = {}
    for nm, c, m in (('a after -r', ra, ro), ('a after -s', sa, so)):
        pw[nm] = {}
        for dlt in (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30):
            fire = 0
            for q in range(60):
                smp = [dict(m[j]) for j in rng.integers(0, len(m), len(c))]
                for x in smp: x['E4'] = max(0.0, x['E4'] - dlt)
                fire += compare(smp, m, seed=300 + q, B=200)['reading'] == 'NARROW'
            pw[nm][str(dlt)] = round(fire / 60, 2)
        print('  power', nm, 'n', len(c), pw[nm])
    json.dump(res, open(OUT, 'w'), indent=1)
