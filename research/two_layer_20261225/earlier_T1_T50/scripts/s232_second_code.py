"""T34: the answer again with separate code.  Nothing imported from the other scripts; only the raw measured darkness (dark2.pkl, far.pkl), the text key, the space widths and my labels are read.
Method: ordinary least squares for the jump, ordinary logistic regression (page constants, SE by page) for the choice qo- or o-, and a plain log-odds score for the whole link.   Usage: python3 s232_second_code.py"""
import csv, json, pickle, re, collections, numpy as np
split = lambda w: re.findall(r'c[ktpf]h|ch|sh|[a-z]', w); rg = np.random.default_rng(3432); OUT = {}
def dummies(col, least=8):
    n = collections.Counter(col); v = sorted(k for k in n if n[k] >= least); ix = {k: i for i, k in enumerate(v)}; M = np.zeros((len(col), len(v)))
    for i, c in enumerate(col):
        if c in ix: M[i, ix[c]] = 1
    return M
def ols_resid(y, blocks): Z = np.hstack([np.ones((len(y), 1))] + blocks); b = np.linalg.lstsq(Z, y, rcond=None)[0]; return y - Z @ b
def logistic(Z, y, group, ridge=1e-3):
    """y may be a share between 0 and 1; returns coefficients and SE clustered on group"""
    b = np.zeros(Z.shape[1]); R = ridge * np.eye(Z.shape[1])
    for _ in range(80):
        p = 1 / (1 + np.exp(-Z @ b)); H = Z.T @ (Z * (p * (1 - p))[:, None]) + R; d = np.linalg.solve(H, Z.T @ (y - p) - R @ b); b += np.clip(d, -2, 2)
        if np.abs(d).max() < 1e-8: break
    I = np.linalg.inv(H); s = Z * (y - p)[:, None]; g = np.array(group); G = np.array([s[g == u].sum(0) for u in sorted(set(group))]); return b, np.sqrt(np.diag(I @ (G.T @ G) @ I)), I @ (G.T @ G) @ I
# ---- read
key = pickle.load(open('work/T33_inkkey_nodraw.pkl', 'rb')); dark = pickle.load(open('work/T34/dark2.pkl', 'rb')); far = pickle.load(open('work/T34/far.pkl', 'rb')); pages = json.load(open('work/T14_pages_scale.json')); gap = {int(r['id']): float(r['E4_gap']) for r in csv.DictReader(open('work/T14_ink_v2.csv'))}
lab = {}; [lab.update({int(k): v / 2 for k, v in json.load(open(f'work/T34/labels_{m}.json')).items()}) for m in ('dev', 'heldout')]
rows = []
for i, k in key.items():
    if i not in dark or not re.fullmatch('[a-z]+', k['L']) or not re.fullmatch('[a-z]+', k['R']): continue
    a, b = (dark[i][1] or {}).get('s1.0_rall', np.nan), (dark[i][0] or {}).get('e1.0_rall', np.nan); fa = far[i][1][0] if i in far and far[i][1] else np.nan; fb = far[i][0][0] if i in far and far[i][0] else np.nan
    rows.append(dict(id=i, pg=k['f'], hand=k['H'], L=split(k['L']), R=split(k['R']), near=a - b, far=fa - fb, gap=gap.get(i, np.nan) / pages[k['f']]['cw'], inside=(k['mark'] == 1 and 1 < k['i'] < k['n'] and pages[k['f']]['cw'] >= 13 and bool(pages[k['f']].get('gaps')))))
at = lambda x, j: x[j] if -len(x) <= j < len(x) else '-'
def freed(name, extra):
    ok = [j for j, r in enumerate(rows) if np.isfinite(r[name])]; R = [rows[j] for j in ok]; C = [[r['pg'] for r in R]] + [[at(r['L'], j) for r in R] for j in ((-1, -2, -3) if extra else (-1, -2))] + [[at(r['R'], j) for r in R] for j in ((0, 1, 2) if extra else (0, 1))]; e = ols_resid(np.array([r[name] for r in R]), [dummies(c) for c in C]); return {R[j]['id']: e[j] for j in range(len(R))}
near, farj = freed('near', False), freed('far', True); S = [r for r in rows if r['inside'] and np.isfinite(r['gap'])]
def chance(j):
    ids = [i for i in lab if i in j]; x = np.array([j[i] for i in ids]); b, _, _ = logistic(np.c_[np.ones(len(x)), x], np.array([lab[i] for i in ids]), ids, 1e-6); return lambda v: 1 / (1 + np.exp(-(b[0] + b[1] * v)))
sd = lambda d: np.std(list(d.values())); both = {i: near[i] / sd(near) + farj[i] / sd(farj) for i in near if i in farj}
for nm, j in (('near ink', near), ('far ink', farj), ('near and far', both)):
    c = chance(j); D = [r for r in S if r['id'] in j]; p = np.array([c(j[r['id']]) for r in D]); pg = [r['pg'] for r in D]; w = np.minimum(np.array([r['gap'] for r in D]), 3); w = ols_resid(w, [dummies(pg), dummies([r['L'][-1] for r in D]), dummies([r['R'][0] for r in D])]); w = np.clip(w, -1, 1.5); P = dummies(pg, 1); inpage = lambda v: v - P @ ((P.T @ v) / P.sum(0)); pc = inpage(p)          # chance of a dip, compared only inside the page
    print(f'{nm}: {len(D)} spaces, {P.shape[1]} pages, chance of a dip {p.mean():.0%}')
    # (A) the link: log-odds of the pair against re-dealt pairs; tables from the other pages; for a kind of opening, tables and re-dealing stay inside that kind
    isq = np.array([r['R'][0] == 'q' for r in D]); iso = np.array([r['R'][0] == 'o' for r in D]); g = np.array(pg); third = np.digitize(w, np.quantile(w, [1 / 3, 2 / 3]))
    def share_lost(m, tag):
        ix = np.where(m)[0]; l = [D[i]['L'][-1] for i in ix]; f = [D[i]['R'][0] for i in ix]; Lk, Fk = sorted(set(l)), sorted(set(f)); li = np.array([Lk.index(x) for x in l]); fi = np.array([Fk.index(x) for x in f]); pi = P[ix].argmax(1); N = np.zeros((P.shape[1], len(Lk), len(Fk))); np.add.at(N, (pi, li, fi), 1); al = N.sum(0); W = []
        for q in range(P.shape[1]): T = al - N[q]; r, c0, n = T.sum(1, keepdims=True), T.sum(0, keepdims=True), T.sum(); W.append(np.log2((T + 5 * c0 / n + 1e-9) / (r + 5) / ((c0 + 1e-9) / n)))
        W = np.array(W); cells = collections.defaultdict(list); [cells[x].append(i) for i, x in enumerate(zip(pi, third[ix]))]; cells = [np.array(v) for v in cells.values()]; null = np.zeros(len(ix))
        for c1 in cells: M = W[pi[c1[0]]][np.ix_(li[c1], fi[c1])]; null[c1] = M.mean(1)          # the mean over every partner in the same page and third of the space: re-dealing done exactly
        y = W[pi, li, fi] - null; Z = np.c_[np.ones(len(ix)), pc[ix], w[ix]]; b = np.linalg.solve(Z.T @ Z, Z.T @ y); e = (y - Z @ b)[:, None] * Z; G = np.array([e[pi == u].sum(0) for u in sorted(set(pi))]); I = np.linalg.inv(Z.T @ Z); V = I @ (G.T @ G) @ I; r = b[1] / b[0]; se = abs(r) * np.sqrt(V[1, 1] / b[1] ** 2 + V[0, 0] / b[0] ** 2 - 2 * V[0, 1] / (b[0] * b[1])); OUT[f'{nm} | {tag}'] = [float(r), float(se), len(ix)]; print(f'   (A) {tag:34s} {len(ix):5d} spaces, excess {b[0]:.3f} bits; at a certain dip {b[1]:+.3f} (SE {V[1, 1] ** .5:.3f}) = share lost {r:+.2f} (SE {se:.2f}) | per character of space {b[2] / b[0]:+.2f}')
    share_lost(np.ones(len(D), bool), 'all openings'); share_lost(isq | iso, 'only the choice q- or o-'); share_lost(~(isq | iso), 'only among the other openings')
    # (B) qo- or o-: ordinary logistic regression, page constants
    k = np.array([r['R'][0] == 'o' or r['R'][:2] == ['q', 'o'] for r in D]); E = np.array([dict(y='y', n='n', r='rs', s='rs', l='l').get(r['L'][-1], 'other') for r in D]); m = k & np.isin(E, ['y', 'n', 'rs', 'l']); u = [x for x in sorted(set(g[m]))]; Pm = np.array([[a == b for b in u] for a in g[m]], float); after = {x: (E[m] == x).astype(float) for x in ('n', 'rs', 'l')}; hard = after['n'] + after['rs']; yq = isq[m].astype(float); pm = pc[m]; wm = w[m]
    Z = np.c_[pm, wm, after['n'], after['rs'], after['l'], hard * pm, after['l'] * pm, hard * wm, after['l'] * wm, Pm]; b, se, V = logistic(Z, yq, list(g[m])); base = -(b[2] * after['n'].sum() + b[3] * after['rs'].sum()) / hard.sum(); r = -b[5] / base; print(f'   (B) qo- or o-, {m.sum()} spaces. log-odds of qo-: after -n/-r/-s lower than after -y by {base:.2f}; a certain dip lowers it after -y by {b[0]:+.2f} (SE {se[0]:.2f}) and moves -n/-r/-s towards -y by {b[5]:+.2f} (SE {se[5]:.2f}; {b[5] / se[5]:.1f} SE) = {b[5] / base:.0%} of the gap; one more character of space moves it by {b[7]:+.2f} (SE {se[7]:.2f})'); OUT[f'{nm} | logistic'] = dict(gap=float(base), dip_after_y=[float(b[0]), float(se[0])], closing=[float(b[5]), float(se[5])], share=float(b[5] / base), space=[float(b[7]), float(se[7])], n=int(m.sum()))
    # (C) plain counts: top tenth of jumps against the lower seven tenths
    v = np.array([j[r['id']] for r in D]); hi, lo = v >= np.quantile(v, .9), v < np.quantile(v, .7); T = {}
    for tag, e in (('-y', ['y']), ('-n, -r, -s', ['n', 'rs']), ('-l', ['l'])):
        z = k & np.isin(E, e); T[tag] = [[float(isq[z & h].mean()), int((z & h).sum())] for h in (hi, lo)]
        for h_i, h in enumerate((hi, lo)): U_ = sorted(set(g[z & h])); a = np.array([[isq[z & h & (g == q)].sum(), (z & h & (g == q)).sum()] for q in U_]); q = a[rg.integers(0, len(U_), (2000, len(U_)))].sum(1); T[tag][h_i].append(float((q[:, 0] / q[:, 1]).std()))
        print(f'   (C) qo- share after {tag:10s} at a dip {T[tag][0][0]:.0%} (SE {T[tag][0][2]:.0%}, {T[tag][0][1]}) | no dip {T[tag][1][0]:.0%} (SE {T[tag][1][2]:.0%}, {T[tag][1][1]})')
    OUT[f'{nm} | counts'] = T
json.dump(OUT, open('work/T34/second_code.json', 'w'), indent=1)
