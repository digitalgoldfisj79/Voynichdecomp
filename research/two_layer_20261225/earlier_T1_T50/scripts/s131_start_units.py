"""T21: at what physical unit does the start's taste live?  Rows of T20 (herbal A read by Notation One's rule); page start profiles; likeness by pair type.
Usage: python3 -I s131_start_units.py"""
import sys, re, json, math, collections, numpy as np
h = open('scripts/s130_start_bounds.py').read(); head = h.split("def fixed(R, rs):")[0]; keep = sys.argv; sys.argv = ['s130']; ns = {}; exec(compile(head, 's130_head', 'exec'), ns); sys.argv = keep; load, toks2 = ns['load'], ns['toks2']
m = load(20261222, full=False); names = [f for f, _ in m['REAL']]; R = toks2([(f, [(ln['pf'], ln['words']) for ln in pg]) for f, pg in m['REAL']], m['parse_lead'])
def where(name):
    mm = re.match(r'f(\d+)([rv])', name); L = int(mm.group(1)); side = mm.group(2)
    if L <= 56: q = (L - 1) // 8; a, b = 8 * q + 1, 8 * q + 8; sh = min(L - a, b - L); first = L - a < b - L
    else: q = 7; sh = {57: 0, 66: 0, 58: 1, 65: 1}[L]; first = L in (57, 58)
    return dict(leaf=L, side=side, quire=q, sheet=(q, sh), face='outer' if (first and side == 'r') or (not first and side == 'v') else 'inner')
W = [where(n) for n in names]; NP = len(names); CL = ['-', 'd', 'o', 'qo', 'y', 's', 'b', 'x']; ci = {c: i for i, c in enumerate(CL)}
def profiles(R):
    q = collections.defaultdict(collections.Counter)
    for r in R: q[(r[3], r[4])][r[2]] += 1
    O = np.zeros((NP, 8)); E = np.zeros((NP, 8))
    for r in R:
        O[r[0], ci[r[2]]] += 1; g = q[(r[3], r[4])]; n = sum(g.values())
        for c, v in g.items(): E[r[0], ci[c]] += v / n
    Z = (O - E) / np.sqrt(E + 0.5); return Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-9)
PT = {}
for i in range(NP):
    for j in range(i + 1, NP):
        a, b = W[i], W[j]; t = 'same leaf' if a['leaf'] == b['leaf'] else ('same sheet, same face' if a['face'] == b['face'] else 'same sheet, other face') if a['sheet'] == b['sheet'] else 'same quire, other sheet' if a['quire'] == b['quire'] else 'other quire'; PT[(i, j)] = t
I = {t: np.array([k for k, v in PT.items() if v == t]) for t in set(PT.values())}; QI = [x for x in (np.array([i for i in range(NP) if W[i]['quire'] == q], dtype=int) for q in range(8)) if len(x)]
def stats(Zn):
    S = Zn @ Zn.T; mean = lambda t: float(S[I[t][:, 0], I[t][:, 1]].mean()); sh = np.concatenate([I['same sheet, same face'], I['same sheet, other face']]); ms = float(S[sh[:, 0], sh[:, 1]].mean()); qo = mean('same quire, other sheet')
    inq = np.concatenate([I[t] for t in I if t != 'other quire']); return dict(R1=mean('same leaf') - qo, R2=ms - qo, R2a=mean('same sheet, same face') - mean('same sheet, other face'), R3=float(S[inq[:, 0], inq[:, 1]].mean()) - mean('other quire')), {t: round(mean(t), 4) for t in I}
def test(R, rg, nperm=2000):
    Zn = profiles(R); real, means = stats(Zn); nl = {k: [] for k in real}
    for _ in range(nperm):
        p = np.arange(NP)
        for qi in QI: p[qi] = rg.permutation(qi)
        s, _ = stats(Zn[p]); [nl[k].append(s[k]) for k in ('R1', 'R2', 'R2a')]; s, _ = stats(Zn[rg.permutation(NP)]); nl['R3'].append(s['R3'])
    return {k: dict(effect=round(real[k], 4), null_sd=round(float(np.std(nl[k], ddof=1)), 4), z=round((real[k] - float(np.mean(nl[k]))) / float(np.std(nl[k], ddof=1)), 1), p=(1 + sum(x >= real[k] for x in nl[k])) / (nperm + 1)) for k in real}, means
def plant(R, tau, unit, rg):
    S = collections.defaultdict(list); out = [None] * len(R); Z = {}
    for i, r in enumerate(R): S[(r[3], r[4])].append(i)
    for ii in S.values():
        q = collections.Counter(R[i][2] for i in ii); ks = sorted(q)
        for i in ii:
            w = W[R[i][0]]; u = R[i][0] if unit == 'page' else w[unit]; ww = np.array([q[k] * math.exp(tau * Z.setdefault((u, k), rg.normal())) for k in ks]); out[i] = ks[rg.choice(len(ks), p=ww / ww.sum())]
    return [(r[0], r[1], c) + r[3:] for r, c in zip(R, out)]
res = {'pairs': {t: int(len(v)) for t, v in I.items()}}; print('pairs by type', res['pairs']); rg = np.random.default_rng(20261900)
for unit, tau in (('page', 0.0), ('page', 0.5), ('leaf', 0.5), ('sheet', 0.5), ('quire', 0.5)):
    z = [test(plant(R, tau, unit, rg), rg, 500)[0] for _ in range(10)]; res[f'planted {unit} taste {tau}'] = {k: dict(found=sum(x[k]['z'] >= 3 for x in z) / 10, mean_z=round(float(np.mean([x[k]['z'] for x in z])), 1), mean_effect=round(float(np.mean([x[k]['effect'] for x in z])), 3)) for k in ('R1', 'R2', 'R2a', 'R3')}; print(f'planted {unit} {tau}', {k: (v['found'], v['mean_z']) for k, v in res[f'planted {unit} taste {tau}'].items()}, flush=True)
real, means = test(R, rg); res['herbal A'] = real; res['herbal A mean likeness by pair type'] = means; print('HERBAL A', real); print('mean likeness', means)
json.dump(res, open('work/s131_units.json', 'w'), indent=1)
