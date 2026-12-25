import sys, io, contextlib, pickle
sys.argv = ['x', 'none', 'S11']
with contextlib.redirect_stdout(io.StringIO()): exec(open('/home/claude/fresh_20261223/scripts/t60_ycol.py').read().split("\nif __name__ == '__main__' and JOB == 'dev'")[0])
rng = random.Random(6464); nr = np.random.default_rng(6464)
def tie(pages, k):
    """pages: list of (folio, [vords]); k: 0 front, 1 sign"""
    P_, X, Lf = [], [], []
    for i, (f, ws) in enumerate(pages):
        lf = re.match(r'f\d+|fRos', f).group(0)
        for w in ws:
            s = split(w)
            if s[1]: P_.append(i); X.append(s[k]); Lf.append(lf)
    P_ = np.array(P_); _, X = np.unique(X, return_inverse=True); _, Lf = np.unique(Lf, return_inverse=True); n = len(X); nx = X.max() + 1
    def I(x): c = np.bincount(P_ * nx + x, minlength=(P_.max() + 1) * nx).reshape(-1, nx) / n; a = c.sum(1, keepdims=True); b = c.sum(0, keepdims=True); m = c > 0; return float((c[m] * np.log2((c / (a @ b + 1e-300))[m])).sum())
    o = I(X); s1 = [I(nr.permutation(X)) for _ in range(200)]; idx = [np.flatnonzero(Lf == l) for l in range(Lf.max() + 1)]
    def inleaf():
        x = X.copy()
        for j in idx: x[j] = nr.permutation(x[j])
        return I(x)
    s2 = [inleaf() for _ in range(100)]; return o - np.mean(s1), np.std(s1, ddof=1), o - np.mean(s2), np.std(s2, ddof=1)
def rep(pages):
    al = [w for _, ws in pages for w in ws]; L_ = [len(ws) for _, ws in pages]
    def r(a):
        j = c = 0
        for n in L_: c += n - len(set(a[j:j + n])); j += n
        return c / len(a)
    o = r(al); s = [r(rng.sample(al, len(al))) for _ in range(100)]; return o, o - np.mean(s), np.std(s, ddof=1)
SEC = {'B herbal': [('A', 'B'), ('B', 'A')], 'herbal A': [('X', 'Y'), ('Y', 'X')], 'bathing': [('bath', 'stars')], 'stars': [('stars', 'bath')]}; out = {}
for sec, parts in SEC.items():
    fol = [(f, on, i) for on, _ in parts for i, (f, _) in enumerate(S[on])]; mk = lambda W: [(f, [w for l in W[on][i] for w in l if re.fullmatch(r'[a-wyz]+', w)]) for f, on, i in fol]
    real = mk({on: plain(S[on]) for on, _ in parts}); print(f"\n== {sec}: {len(real)} pages, {sum(len(w) for _, w in real)} vords", flush=True)
    def show(nm, Ps):
        T = {}
        for k, l in ((1, 'sign'), (0, 'front')): v = np.array([tie(p, k) for p in Ps]); T[l] = v
        r = np.array([rep(p) for p in Ps]); out[(sec, nm)] = (T, r); sd = lambda x: f" (draws SD {np.std(x, ddof=1):.3f})" if len(x) > 1 else ''
        print(f"{nm:26s} " + ' | '.join(f"{l}: page {T[l][:,0].mean():+.3f}{sd(T[l][:,0])} null SD {T[l][:,1].mean():.3f}; beyond leaf {T[l][:,2].mean():+.3f} null SD {T[l][:,3].mean():.3f}" for l in ('sign', 'front')) + f" | already on page {r[:,0].mean():.1%}, over shuffle {r[:,1].mean():+.1%} (SD {r[:,2].mean():.1%})", flush=True)
    show('manuscript', [real]); ents = [rng.sample(ENT, len(ENT)) for _ in range(10)]
    for col in ('old', 'placebo'): show('plain list, ' + {'old': 'two columns', 'placebo': '-a column'}[col], [mk(W) for W in draws3('S0', col, 'S11', parts, ents)[0]])
    for p, nm in (('n', 'Naibbe Nat. Hist.'), ('c', 'Naibbe Caesar')):
        W, j = {}, 0
        for on, _ in parts: W[on] = pour(S[on], NS[p], j); j += sum(len(l) for _, ls in S[on] for _, l in ls)
        show(nm, [mk(W)])
pickle.dump(out, open('/home/claude/fresh_20261223/work/t64_page_tie.pkl', 'wb'))
