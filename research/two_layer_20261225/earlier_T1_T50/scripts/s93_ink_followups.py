"""T14-b follow-ups on the frozen E4 readings: F1 a-, o-, ch- after the same last glyph; F2 gap before and after each vord class (regression); F3 joined pairs.
Usage: python3 -I s93_ink_followups.py OUTJSON"""
import sys, json, re, csv, os, math, pickle, collections
import numpy as np
OUT = sys.argv[1]; src = open('scripts/s91_ink_test.py').read().split("\nif __name__ == '__main__':")[0].replace("OUT = sys.argv[1]; ", "")
exec(src); res = {}; S = [x for x in X if x['f'] in PRIMARY]; pgs = sorted(PRIMARY); UNIT = re.compile(r'c[ktpf]h|ch|sh|[a-z]'); nu = lambda w: len(UNIT.findall(w)); f0 = lambda w: UNIT.findall(w)[0]
# ---------------- F1
GL = [g for g in ('r', 's', 'n', 'l', 'y', 'd', 'o') if all(len(pick(S, g, c)) >= 20 for c in ('a', 'o', 'ch'))]; bypage = collections.defaultdict(list); [bypage[x['f']].append(x) for x in S if x['lg'] in GL and x['fg'] in ('a', 'o', 'ch')]
def f1(P, G=GL):
    num = collections.defaultdict(float); w = 0
    for g in G:
        m = {c: [x['E4'] for x in P if x['lg'] == g and x['fg'] == c] for c in ('a', 'o', 'ch')}
        if min(len(v) for v in m.values()) < 3: continue
        n = len(m['a']); w += n; num['ch-a'] += n * (np.median(m['ch']) - np.median(m['a'])); num['o-ch'] += n * (np.median(m['o']) - np.median(m['ch'])); num['o-a'] += n * (np.median(m['o']) - np.median(m['a']))
    return {k: v / w for k, v in num.items()}
rng = np.random.default_rng(41); d = f1(S); bs = [f1([x for j in rng.integers(0, len(pgs), len(pgs)) for x in bypage[pgs[j]]]) for _ in range(600)]; r = res['F1'] = {'last glyphs used': GL, 'medians': {f'after -{g}': {c + '-': [len(pick(S, g, c)), round(float(np.median([x['E4'] for x in pick(S, g, c)])), 2)] for c in ('a', 'o', 'ch', 'sh') if len(pick(S, g, c)) >= 20} for g in GL}}
for k in ('ch-a', 'o-ch', 'o-a'): se = float(np.std([b[k] for b in bs])); r[k] = dict(D=round(float(d[k]), 3), se=round(se, 3), ratio=round(float(d[k] / se), 1))
r['reading'] = [n for n, k in (('A- CLOSE', 'ch-a'), ('O- FAR', 'o-ch')) if r[k]['D'] >= 0.15 and r[k]['ratio'] >= 3] or ['NEITHER']; print('F1', r['reading'], {k: r[k] for k in ('ch-a', 'o-ch', 'o-a')}); [print('   ', k, v) for k, v in r['medians'].items()]
d_r = f1(S, ['r']); print('   after -r only:', {k: round(float(v), 3) for k, v in d_r.items()}); r['after -r only'] = {k: round(float(v), 3) for k, v in d_r.items()}
# ---------------- F2
CL = ('a', 'o', 'q', 'd', 'l', 'k', 't', 'y', 's', 'r', 'sh'); lenc = lambda n: min(n, 7); place = lambda x: 'first' if x['i'] == 1 else 'last' if x['n'] - x['i'] == 0 else 'last but one' if x['n'] - x['i'] == 1 else 'mid'
def design(P):
    cats = [('pg', lambda x: x['f']), ('Lend', lambda x: x['lg']), ('Rfirst', lambda x: x['fg'] if x['fg'] in CL or x['fg'] == 'ch' else 'z'), ('Lfirst', lambda x: f0(x['L']) if f0(x['L']) in CL or f0(x['L']) == 'ch' else 'z'), ('Llen', lambda x: lenc(nu(x['L']))), ('Rlen', lambda x: lenc(nu(x['R']))), ('place', place)]
    base = {'Rfirst': 'ch', 'Lfirst': 'ch', 'Lend': 'y', 'Llen': 4, 'Rlen': 4, 'place': 'mid'}; names, cols = [], []
    for c, fn in cats:
        v = [fn(x) for x in P]; lv = sorted(set(v), key=str)
        for l in lv:
            if c != 'pg' and l == base[c]: continue
            names.append((c, l)); cols.append(np.array([u == l for u in v], float))
    return names, np.column_stack(cols)
names, Xm = design(S); y = np.array([x['E4'] for x in S]); pid = np.array([pgs.index(x['f']) for x in S]); XtX = [Xm[pid == p].T @ Xm[pid == p] for p in range(len(pgs))]; Xty = [Xm[pid == p].T @ y[pid == p] for p in range(len(pgs))]
def fit(w, xtx=XtX, xty=Xty): A = sum(w[p] * xtx[p] for p in range(len(pgs))); b = sum(w[p] * xty[p] for p in range(len(pgs))); return np.linalg.solve(A + 1e-6 * np.eye(len(A)), b)
beta = fit(np.ones(len(pgs))); boot = np.array([fit(np.bincount(rng.integers(0, len(pgs), len(pgs)), minlength=len(pgs)).astype(float)) for _ in range(500)]); ix = {n: i for i, n in enumerate(names)}
# known answers: planted 0.20 before a random fifth of ch- vords; an unplanted random dummy
ch = [i for i, x in enumerate(S) if x['fg'] == 'ch']; got, nul = [], []
for t in range(40):
    z = np.zeros(len(S)); z[rng.choice(ch, len(ch) // 5, replace=False)] = 1; X2 = np.column_stack([Xm, z]); A = X2.T @ X2 + 1e-6 * np.eye(X2.shape[1]); got.append(np.linalg.solve(A, X2.T @ (y - 0.20 * z))[-1]); nul.append(np.linalg.solve(A, X2.T @ y)[-1])
res['F2 known answers'] = dict(planted=-0.20, recovered_mean=round(float(np.mean(got)), 3), recovered_sd=round(float(np.std(got)), 3), unplanted_mean=round(float(np.mean(nul)), 3), unplanted_sd=round(float(np.std(nul)), 3)); print('F2 known answers', res['F2 known answers'])
t = res['F2 (letter widths against ch- vords)'] = {}
for c in CL:
    b1, s1 = beta[ix[('Rfirst', c)]], boot[:, ix[('Rfirst', c)]].std(); b2, s2 = beta[ix[('Lfirst', c)]], boot[:, ix[('Lfirst', c)]].std(); t[c + '-'] = dict(before=round(float(b1), 3), se_before=round(float(s1), 3), after=round(float(b2), 3), se_after=round(float(s2), 3), n_before=sum(x['fg'] == c for x in S), n_after=sum(f0(x['L']) == c for x in S)); print(f"   {c + '-':4s} before {b1:+.3f} ({s1:.3f}) n {t[c + '-']['n_before']:5d} | after {b2:+.3f} ({s2:.3f}) n {t[c + '-']['n_after']:5d}")
a = t['a-']; bn = a['before'] <= -0.15 and a['before'] <= -3 * a['se_before']; an = a['after'] <= -0.15 and a['after'] <= -3 * a['se_after']; ao = abs(a['after']) + 2 * a['se_after'] < 0.15
res['F2 reading'] = 'CLOSE ON BOTH SIDES' if bn and an else 'LEANS LEFT' if bn and ao else 'CLOSE BEFORE, AFTER INCONCLUSIVE' if bn else 'NOT CLOSE BEFORE'; print('F2 reading for a- vords:', res['F2 reading'])
ln = res['F2 glyph-count effects (against 4 units)'] = {'left vord': {str(k[1]): [round(float(beta[i]), 3), round(float(boot[:, i].std()), 3)] for k, i in ix.items() if k[0] == 'Llen'}, 'right vord': {str(k[1]): [round(float(beta[i]), 3), round(float(boot[:, i].std()), 3)] for k, i in ix.items() if k[0] == 'Rlen'}}; print('   glyph counts, left vord', ln['left vord']); print('   glyph counts, right vord', ln['right vord'])
do = beta[ix[('Rfirst', 'o')]] - beta[ix[('Rfirst', 'a')]]; so = (boot[:, ix[('Rfirst', 'o')]] - boot[:, ix[('Rfirst', 'a')]]).std(); res['F2 o- minus a- before, all else equal'] = dict(D=round(float(do), 3), se=round(float(so), 3), ratio=round(float(do / so), 1)); print('   o- minus a- before, with length, place, page and last glyph taken into account:', res['F2 o- minus a- before, all else equal'])
# ---------------- F3
P0 = pickle.load(open('work/s76_breaks.pkl', 'rb')); inner = P0['inner']; hd = P0['hdr']; BX = json.load(open('ext3/voynichstats_spaces/voynichese-boxes.json'))['folios']; inn = {(q['f'], q['box'], q['i']): q['w'] for q in inner}; have = {(q['f'], q['box']) for q in inner}; f3 = {}
for a1, b1 in (('r', 'a'), ('r', 'o'), ('s', 'a'), ('s', 'o')):
    n = wide = wide6 = 0
    for f, p in BX.items():
        if hd.get(f, {}).get('$L') != 'B' or hd.get(f, {}).get('$H') not in ('2', '3'): continue
        for bi, bx in enumerate(p['boxes']):
            if (f, bi) not in have or not re.fullmatch(r'[a-z]+', bx[5] or ''): continue
            for k in range(len(bx[5]) - 1):
                if bx[5][k] == a1 and bx[5][k + 1] == b1: g = inn.get((f, bi, k), 0.0); n += 1; wide += g >= 0.4; wide6 += g >= 0.6
    f3[f'{a1} then {b1}'] = dict(joined_pairs=n, share_gap_04=round(wide / n, 3), n_04=wide, share_gap_06=round(wide6 / n, 3))
pa, po = f3['r then a'], f3['r then o']; p = (pa['n_04'] + po['n_04']) / (pa['joined_pairs'] + po['joined_pairs']); z = (po['share_gap_04'] - pa['share_gap_04']) / math.sqrt(p * (1 - p) * (1 / pa['joined_pairs'] + 1 / po['joined_pairs'])) if 0 < p < 1 else 0.0
res['F3'] = dict(**f3, z_ro_minus_ra=round(z, 2), reading='THRESHOLD POSSIBLE' if po['share_gap_04'] - pa['share_gap_04'] >= 0.05 and z >= 2 else 'NOT SUPPORTED'); print('F3', res['F3'])
# ---------------- descriptive table
os.makedirs('out/ink', exist_ok=True)
with open('out/ink/T14_ink_gap_table.csv', 'w', newline='') as fh:
    w = csv.writer(fh); w.writerow(['last glyph of the left vord', 'first glyph of the right vord', 'breaks', 'median ink gap (letter widths)', 'quartile 1', 'quartile 3', 'median box gap (letter widths)', 'share marked doubtful'])
    for g in ('y', 'n', 'r', 'l', 's', 'o', 'd', 'm'):
        for c in ('a', 'o', 'ch', 'sh', 'q', 'd', 'l', 'k', 't', 'y', 's', 'r', 'p', 'cth', 'ckh'):
            v = [x for x in S if x['lg'] == g and x['fg'] == c]
            if len(v) >= 30: q = np.quantile([x['E4'] for x in v], [.25, .5, .75]); w.writerow([g, c, len(v), round(float(q[1]), 2), round(float(q[0]), 2), round(float(q[2]), 2), round(float(np.median([x['box_page'] for x in v])), 2), round(sum(x['mark'] == 2 for x in v) / len(v), 3)])
json.dump(res, open(OUT, 'w'), indent=1)
