"""T34 placebo: does a dip one space earlier or later weaken the link here?   Usage: python3 s235_placebo.py"""
import sys; exec(compile(open('/home/claude/scripts/s233_misread.py').read().rsplit("if __name__ ==", 1)[0], 's233', 'exec'), globals())
if __name__ == '__main__':
    X = load4(); OUT = {}; Y = labels(); ids, K, c, Jall, *_r = G19['jump'](); at = {(k['f'], k['line'], k['i']): j for j, k in enumerate(K)}; fj = farjump()[0]; y2 = np.array(list(Y.values()), float); lf = logit(np.array([fj.get(i, np.nan) for i in Y]), y2 / 2); f = np.array([x['R'][0] for x in X], dtype=object); oq = np.array([x['R'][0] == 'o' or x['R'][:2] == ['q', 'o'] for x in X]); al = np.ones(len(X), bool)
    def side(step, kind):
        o = []
        for x in X: j = at.get((x['pg'], x['line'], x['i'] + step)); o.append(np.nan if j is None else (Jall[j] if kind == 'near' else fj.get(int(ids[j]), np.nan)))
        return np.array(o)
    for kind in ('near', 'far'):
        V = [side(s, kind) for s in (0, -1, 1)]; P = [np.where(np.isfinite(v), (dipodds(np.nan_to_num(v))[0] if kind == 'near' else 1 / (1 + np.exp(-(lf[0] + lf[1] * np.nan_to_num(v))))), np.nan) for v in V]; ok = np.all([np.isfinite(p) for p in P], 0)
        for nm, m in (('all openings', al), ('only qo- or o-', oq), ('other openings', np.array([a not in 'qo' for a in f]))):
            q = m & ok; b, se = runx([x for x, z in zip(X, q) if z], P[0][q], f[q], [P[1][q], P[2][q]]); r = {n: [float(b[i]), float(se[i])] for n, i in (('here', 1), ('one space earlier', 3), ('one space later', 4))}; OUT[f'{kind} | {nm}'] = dict(r, n=int(q.sum())); print(f'   {kind:4s} ink, {nm:16s} n {q.sum():5d} | dip here {b[1]:+.2f} (SE {se[1]:.2f}) | one space earlier {b[3]:+.2f} ({se[3]:.2f}) | one space later {b[4]:+.2f} ({se[4]:.2f})', flush=True)
    # rise inside the vord before the space, against the jump at the space, both per SD
    D = pickle.load(open('work/T34/dark2.pkl', 'rb')); pos = {int(i): j for j, i in enumerate(ids)}; g = lambda k: np.array([(D[int(i)][0] or {}).get(k, np.nan) for i in ids], float); wid = g('width'); L = [U(k['L']) for k in K]; ris = np.where(wid >= 2.2, g('e1.0_rall') - g('s1.0_rall'), np.nan); ris = G19['free'](ris, c['pg'], [x[0] for x in L], [x[1] if len(x) > 1 else '-' for x in L], c['l1'], c['l2'], [min(len(x), 8) for x in L]); r = np.array([ris[pos[x['id']]] for x in X]); J = np.array([x['J'] for x in X]); z = lambda v: v / np.nanstd(v)
    for nm, m in (('all openings', al), ('only qo- or o-', oq)): q = m & np.isfinite(r); b, se = runx([x for x, k in zip(X, q) if k], z(J)[q], f[q], [z(r)[q]]); OUT[f'inside | {nm}'] = dict(here=[float(b[1]), float(se[1])], inside=[float(b[3]), float(se[3])], n=int(q.sum())); print(f'   per SD, {nm:16s} n {q.sum():5d} | jump at the space {b[1]:+.3f} (SE {se[1]:.3f}) | rise inside the vord before {b[3]:+.3f} ({se[3]:.3f})')
    json.dump(OUT, open('work/T34/placebo.json', 'w'), indent=1)
