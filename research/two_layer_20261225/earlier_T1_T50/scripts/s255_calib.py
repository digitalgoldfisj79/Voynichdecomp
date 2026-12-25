"""T35: does a chance of 0.4 mean 40% on pages the reading was not tuned on?  Slope of the eye's label on the chance, fresh strips and old ones.  Then the chances refitted on all 761 labels (side readings)."""
import sys; exec(compile(open('/home/claude/scripts/s246_third.py').read().rsplit("if __name__ ==", 1)[0], 's246', 'exec'), globals())
O = pickle.load(open('work/T35/chance.pkl', 'rb')); T = {int(i): v for i, v in json.load(open('work/T35/labels_third.json')).items()}; Y = labels(); r = np.random.default_rng(3550)
for nm in ('T34', 'new', 'away'):
    for tag, L in (('fresh six pages', T), ('first twelve pages', Y), ('all', {**T, **Y})):
        i = [k for k in L if k in O[nm]]; p = np.array([O[nm][k] for k in i]); y = np.array([L[k] for k in i]) / 2; f = lambda q: np.polyfit(p[q], y[q], 1); a = f(np.arange(len(p))); bs = np.array([f(r.integers(0, len(p), len(p)))[0] for _ in range(1000)]); print(f'{nm:5s} {tag:20s} n {len(p)}: label = {a[1]:+.2f} + {a[0]:.2f} x chance (SE {bs.std():.2f})')
F, _ = feats(); W = windows(5); ids = [i for i in F if i in W]; A = np.array([np.r_[F[i], W[i]] for i in ids]); mu, sd = np.nanmean(A, 0), np.nanstd(A, 0); Z = np.nan_to_num((A - mu) / sd); at = {i: k for k, i in enumerate(ids)}; L = {i: v for i, v in {**T, **Y}.items() if i in at}; k = np.array([at[i] for i in L]); y = np.array(list(L.values())) / 2
for nm, s in {'T34 all labels': [0], 'new all labels': [7, 8, 12, 13], 'away all labels': [1, 4]}.items(): b = ridge_logit(np.c_[np.ones(len(y)), Z[k][:, s]], y, 1.); O[nm] = dict(zip(ids, 1 / (1 + np.exp(-np.c_[np.ones(len(Z)), Z[:, s]] @ b)))); v = np.array(list(O[nm].values())); print(f'{nm:16s} mean {v.mean():.3f} spread {v.std():.3f}')
pickle.dump(O, open('work/T35/chance.pkl', 'wb'))
