"""T35 step 3b: dips from the single windows on both sides of the space (corrected for page, glyph, neighbours, place), weights learned on the 503 development labels, page by page left out."""
import sys; sys.argv = ['x', 'none']; exec(compile(open('/home/claude/scripts/s244_detector.py').read().rsplit("if __name__ ==", 1)[0], 's244', 'exec'), globals())
def windows(k=4):
    """per space: the k corrected windows before it and the k after it (missing: the mean of what is there on that side)"""
    V = pickle.load(open('work/T35/level.pkl', 'rb')); R = V['rows']; res = V['res'].astype(float); st = V['start']; line = np.zeros(len(R), int); line[st[1:-1]] = 1; line = np.cumsum(line); K = pickle.load(open('work/T33_inkkey_nodraw.pkl', 'rb')); ix = {(v['f'], v['line'], v['i']): i for i, v in K.items()}; W = {}
    for j, r in enumerate(R):
        if r[3] != 0 or r[2] == 0: continue
        i = ix.get((r[0], r[1], r[2]));
        if i is None: continue
        a = [res[j - 1 - m] if j - 1 - m >= 0 and line[j - 1 - m] == line[j] else np.nan for m in range(k)]; b = [res[j + m] if j + m < len(R) and line[j + m] == line[j] else np.nan for m in range(k)]
        ma, mb = np.nanmean(a) if np.isfinite(a).any() else np.nan, np.nanmean(b) if np.isfinite(b).any() else np.nan; W[i] = np.array([x if np.isfinite(x) else ma for x in a] + [x if np.isfinite(x) else mb for x in b])
    return W
def cv(Z, y, P, lam=1.0):
    p = np.zeros(len(y))
    for q in sorted(set(P)): tr = P != q; b = ridge_logit(np.c_[np.ones(tr.sum()), Z[tr]], y[tr], lam); p[~tr] = 1 / (1 + np.exp(-np.c_[np.ones((~tr).sum()), Z[~tr]] @ b))
    return p
if __name__ == '__main__':
    F, names = feats(); W = windows(5); F = {i: np.r_[F[i], W[i]] for i in F if i in W}; A = np.array(list(F.values())); mu, sd = np.nanmean(A, 0), np.nanstd(A, 0); Z0 = np.nan_to_num((A - mu) / sd); ids = list(F); at = {i: k for k, i in enumerate(ids)}; pg = {int(k): v['f'] for k, v in pickle.load(open('work/T33_inkkey_nodraw.pkl', 'rb')).items()}; Yd = {i: v for i, v in labels().items() if i in at}; k = np.array([at[i] for i in Yd]); y = np.array(list(Yd.values())) / 2; P = np.array([pg[i] for i in Yd]); m = y != .5; n = 7
    V = {'near jump': [0], 'near, far, level': [0, 1, 3], 'all seven': list(range(7)), 'windows 1 each side': [n, n + 5], 'windows 2': [n, n + 1, n + 5, n + 6], 'windows 3': [n, n + 1, n + 2, n + 5, n + 6, n + 7], 'windows 4': list(range(n, n + 4)) + list(range(n + 5, n + 9)), 'windows 5': list(range(n, n + 10)), 'near + windows 3': [0, n, n + 1, n + 2, n + 5, n + 6, n + 7], 'near, far, level + windows 3': [0, 1, 3, n, n + 1, n + 2, n + 5, n + 6, n + 7], 'all seven + windows 5': list(range(17))}
    for nm, s in V.items():
        for lam in (1., 10.):
            p = cv(Z0[k][:, s], y, P, lam); b = ridge_logit(np.c_[np.ones(len(y)), Z0[k][:, s]], y, lam); allp = 1 / (1 + np.exp(-np.c_[np.ones(len(Z0)), Z0[:, s]] @ b)); print(f'{nm:32s} pull {lam:4.0f}: AUC {G19["auc"](p[m], (y[m] == 1).astype(int)):.3f}  log loss {loss(p, y):.3f} | all spaces: mean {allp.mean():.2f} spread {allp.std():.3f}')
