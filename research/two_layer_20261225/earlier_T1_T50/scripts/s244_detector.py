"""T35 step 3: which reading of the ink ranks and grades my by-eye dips best?  Development on the 503 labels of T34, page by page left out; then, once, the 258 fresh labels.
Usage: python3 s244_detector.py dev | held"""
import sys; MODED = sys.argv[1]; exec(compile(open('/home/claude/scripts/s233_misread.py').read().rsplit("if __name__ ==", 1)[0], 's233', 'exec'), globals())
def feats():
    """per space: T34's near jump and far jump; the level model's chance of a dip, also with the ink at the space unused; the change of level; how dry the pen was; whole vord against whole vord"""
    V = pickle.load(open('work/T35/level.pkl', 'rb')); ids, K, c, J, raw, bef, aft = G19['jump'](); fj, fa, fb = farjump(); lg = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4))); D2 = pickle.load(open('work/T34/dark2.pkl', 'rb')); g = lambda s, k: np.array([(D2[i][s] or {}).get(k, np.nan) for i in ids], float); w = g(1, 'a_rall') - g(0, 'a_rall'); L = [U(k['L']) for k in K]; R = [U(k['R']) for k in K]; at = lambda x, j: x[j] if -len(x) <= j < len(x) else '-'
    whole = G19['free'](w, c['pg'], c['l1'], c['r1'], c['l2'], c['r2'], [x[0] for x in L], [x[-1] for x in R], [min(len(x), 8) for x in L], [min(len(x), 8) for x in R]); F = {}
    for j, i in enumerate(ids):
        i = int(i); d = V['dip'].get(i)
        if d is None: continue
        F[i] = np.array([J[j], fj.get(i, np.nan), whole[j], lg(d[0]), lg(d[1]), d[3] - d[2], d[2]])
    return F, ['near jump (T34)', 'far jump (T34)', 'whole vords', 'level model', 'level model, ink at the space unused', 'change of level', 'level before']
def ridge_logit(Z, y, lam=1.0):
    b = np.zeros(Z.shape[1]); P = lam * np.eye(Z.shape[1]); P[0, 0] = 1e-6
    for _ in range(80): p = 1 / (1 + np.exp(-Z @ b)); d = np.linalg.solve(Z.T @ (Z * (p * (1 - p))[:, None]) + P, Z.T @ (y - p) - P @ b); b += np.clip(d, -2, 2)
    return b
def loss(p, y): p = np.clip(p, 1e-4, 1 - 1e-4); return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())
SETS = {'T34: near jump': [0], 'T34: near and far': [0, 1], 'level model alone': [3], 'level model, change of level': [3, 5], 'near, far, whole vords': [0, 1, 2], 'near, far, level model': [0, 1, 3], 'near, far, whole, level model, unused, change, before': [0, 1, 2, 3, 4, 5, 6], 'ink away from the space only (far, model with the space unused)': [1, 4]}
if __name__ == '__main__':
    F, names = feats(); A = np.array(list(F.values())); mu, sd = np.nanmean(A, 0), np.nanstd(A, 0); S = lambda ids: np.nan_to_num((np.array([F[i] for i in ids]) - mu) / sd); pg = {int(k): v['f'] for k, v in pickle.load(open('work/T33_inkkey_nodraw.pkl', 'rb')).items()}; Yd = {i: v for i, v in labels().items() if i in F}; ids = list(Yd); y = np.array([Yd[i] for i in ids]) / 2; P = np.array([pg[i] for i in ids]); Z = S(ids); print(f'development: {len(ids)} labels, {len(set(P))} pages'); OUT = {}
    if MODED == 'dev':
        for j, n in enumerate(names): v = Z[:, j]; m = y != .5; print(f'   {n:40s} AUC clear against none {G19["auc"](v[m], (y[m] == 1).astype(int)):.3f}')
        for nm, s in SETS.items():
            p = np.zeros(len(y))
            for q in set(P): tr = P != q; b = ridge_logit(np.c_[np.ones(tr.sum()), Z[tr][:, s]], y[tr]); p[~tr] = 1 / (1 + np.exp(-np.c_[np.ones((~tr).sum()), Z[~tr][:, s]] @ b))
            m = y != .5; b = ridge_logit(np.c_[np.ones(len(y)), Z[:, s]], y); allp = 1 / (1 + np.exp(-np.c_[np.ones(len(A)), np.nan_to_num((A - mu) / sd)[:, s]] @ b)); OUT[nm] = [G19['auc'](p[m], (y[m] == 1).astype(int)), loss(p, y), float(allp.std()), float(allp.mean())]; print(f'   {nm:66s} left-out pages: AUC {OUT[nm][0]:.3f}, log loss {OUT[nm][1]:.3f} (base {loss(np.full(len(y), y.mean()), y):.3f}) | over all spaces: mean chance {allp.mean():.2f}, spread {allp.std():.3f}')
        json.dump(OUT, open('work/T35/detector_dev.json', 'w'), indent=1)
