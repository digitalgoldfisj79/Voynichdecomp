"""T5 LINE HABIT library (imported by s44 onward; no main block).
Text -> arrays; the frozen same-line / next-line Q statistics of s40 (full vord; all pairs at least two edits apart; form-unrelated
pairs = different first glyph unit, different ending piece, at least three edits apart); the piece null; and a line-by-line DEALER:
each page's own vords are dealt into the page's lines, every position keeping its place in the line, first glyph unit and ending
piece (exactly what the piece null keeps), with a stated habit of strength beta.  The dealer is the least-structured arrangement that
has a given amount of the habit (Metropolis sampler in scripts/linegibbs.c); beta is fitted so that the dealt text has the same amount
of the habit as the text under study.  Habits are pair kernels K[a][b] summed over same-line pairs."""
import sys, os, re, json, ctypes, random, subprocess, collections
import numpy as np
from pathlib import Path
from rapidfuzz import process
from rapidfuzz.distance import Levenshtein
_argv = sys.argv[:]
_src = open('scripts/s40_record_adjacent.py').read().split("if __name__ == '__main__':")[0]
_ns = {'__name__': 'A'}; sys.argv = [_argv[0], '/dev/null']; exec(compile(_src, 's40_head', 'exec'), _ns); sys.argv = _argv
L, S, zl3b_pages, measure_pairs = _ns['L'], _ns['S'], _ns['zl3b_pages'], _ns['measure_pairs']; seg_crib = S.seg_crib
_LIB = None
def lib():
    global _LIB
    if _LIB is None:
        so, c = Path('work/libgibbs.so'), Path('scripts/linegibbs.c')
        if not so.exists() or so.stat().st_mtime < c.stat().st_mtime: subprocess.check_call(['gcc', '-O3', '-march=native', '-shared', '-fPIC', '-o', str(so), str(c), '-lm'])
        _LIB = ctypes.CDLL(str(so.resolve())); i32 = np.ctypeslib.ndpointer(np.int32, flags='C_CONTIGUOUS'); f32 = np.ctypeslib.ndpointer(np.float32, flags='C_CONTIGUOUS')
        _LIB.gibbs.argtypes = [i32, i32, i32, i32, i32, i32, f32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int64, ctypes.c_uint64]; _LIB.gibbs.restype = ctypes.c_int64
        f64 = np.ctypeslib.ndpointer(np.float64, flags='C_CONTIGUOUS')
        _LIB.gibbs2.argtypes = [i32, i32, i32, i32, i32, i32, ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int64, ctypes.c_uint64, f32, f64, f32, ctypes.c_double]; _LIB.gibbs2.restype = ctypes.c_int64
    return _LIB
BENCH = re.compile(r'c[ktpf]h')
def middle_len(w): return max(0, len(w) - len(L.first_unit(w)) - len(seg_crib(w)[-1]))
FEATURES = collections.OrderedDict([                      # naive character features of the whole vord (fixed list, written before any Voynich look)
    ('gallows letter (k, t, p, f or none)', lambda w: (re.search(r'[ktpf]', w) or [None])[0] if re.search(r'[ktpf]', w) else '-'),
    ('benched gallows present', lambda w: bool(BENCH.search(w))),
    ('longest run of e (0, 1, 2, 3+)', lambda w: min(max((len(x) for x in re.findall(r'e+', w)), default=0), 3)),
    ('a present', lambda w: 'a' in w),
    ('number of o (0, 1, 2+)', lambda w: min(w.count('o'), 2)),
    ('ch present (outside a bench)', lambda w: 'ch' in BENCH.sub('', w)),
    ('sh present', lambda w: 'sh' in w),
    ('d present', lambda w: 'd' in w),
    ('l present', lambda w: 'l' in w),
    ('r present', lambda w: 'r' in w),
    ('length in letters (3 or fewer to 8+)', lambda w: min(max(len(w), 3), 8)),
    ('length of the middle (0 to 4+)', lambda w: min(middle_len(w), 4)),
])
class Prep:
    def __init__(self, pages, line_class=None, seg=None, nextline=True, tclass=None, lenfn=len):
        toks, pg, pos, ls, ll, lc, idx, sg = [], [], [], [], [], [], [], []; self.lines = []
        for pi, p in enumerate(pages):
            for li, Ln in enumerate(p):
                n = len(Ln); s0 = len(toks); self.lines.append((pi, s0, n)); c = line_class[pi][li] if line_class is not None else 0
                for j, w in enumerate(Ln):
                    toks.append(w); pg.append(pi); pos.append(3 if n == 1 else 0 if j == 0 else 1 if j == n - 1 else 2); ls.append(s0); ll.append(n); lc.append(c); idx.append(j)
                    sg.append(seg[pi][li][j] if seg is not None else 0)
        self.toks = toks; self.types = types = sorted(set(toks)); tid = {w: i for i, w in enumerate(types)}; self.T = T = len(types); self.n = n = len(toks)
        self.tok = np.array([tid[w] for w in toks], dtype=np.int32); self.pg = pg = np.array(pg, dtype=np.int64); self.pos = pos = np.array(pos, dtype=np.int64)
        self.lstart = np.array(ls, dtype=np.int32); self.llen = np.array(ll, dtype=np.int32); lc = np.array(lc, dtype=np.int64); self.idx = np.array(idx, dtype=np.int64)
        self.seg = np.array(sg, dtype=np.int64); self.NP = int(pg.max()) + 1; self.ph = np.array([w.startswith('?') for w in types])
        D = process.cdist(types, types, scorer=Levenshtein.distance, score_cutoff=2, dtype=np.uint8, workers=2); self.near1, self.near2 = D <= 1, D <= 2
        def ids(f):
            m = {}; return np.array([m.setdefault(f(w), len(m)) for w in types], dtype=np.int64)
        self.ids = ids; self.f1, self.lpc = f1, lpc = ids(L.first_unit), ids(lambda w: seg_crib(w)[-1]); t64 = self.tok.astype(np.int64)
        self.strat = strat = ((((pg * (int(lc.max()) + 1) + lc) * 4 + pos) * (int(f1.max()) + 1) + f1[t64]) * (int(lpc.max()) + 1) + lpc[t64])
        if tclass is not None: tc = ids(tclass); self.strat = strat = strat * (int(tc.max()) + 1) + tc[t64]            # optional extra per-vord class in the strata
        self.order1 = np.lexsort((np.arange(n), strat)); u, inv, cnt = np.unique(strat, return_inverse=True, return_counts=True); st = np.concatenate(([0], np.cumsum(cnt)[:-1]))
        self.sorder = np.ascontiguousarray(self.order1, dtype=np.int32); self.sstart = np.ascontiguousarray(st[inv], dtype=np.int32); self.scount = np.ascontiguousarray(cnt[inv], dtype=np.int32)
        self.movable = float(cnt[cnt > 1].sum()) / n; PI, PJ, NI, NJ = [], [], [], []
        for pi, s0, m in self.lines:
            if m > 1:
                i, j = np.triu_indices(m, 1); PI.append(i + s0); PJ.append(j + s0)
        self.PI = np.concatenate(PI); self.PJ = np.concatenate(PJ); self.PP = pg[self.PI]; self.nextline = nextline
        if nextline:
            for (p1, s1, n1), (p2, s2, n2) in zip(self.lines, self.lines[1:]):
                if p1 == p2:
                    i, j = np.meshgrid(np.arange(n1) + s1, np.arange(n2) + s2, indexing='ij'); NI.append(i.ravel()); NJ.append(j.ravel())
            self.NI = np.concatenate(NI); self.NJ = np.concatenate(NJ); self.NPP = pg[self.NI]
        self.lens = np.array([5 if w.startswith('?') else lenfn(w) for w in types], dtype=np.float64)
        self.lens32 = np.ascontiguousarray(self.lens, dtype=np.float32)
    def clone(self, t):
        import copy; q = copy.copy(self); q.tok = np.ascontiguousarray(t, dtype=np.int32); return q
    def pages_of(self, t):
        out = [[] for _ in range(self.NP)]
        for pi, s0, m in self.lines: out[pi].append([self.types[int(x)] for x in t[s0:s0 + m]])
        return out
    # ---- the frozen statistics
    def masks(self, a, b):
        ok = ~(self.ph[a] | self.ph[b]) & (a != b)
        return ok & ~self.near1[a, b], ok & ~self.near2[a, b] & (self.f1[a] != self.f1[b]) & (self.lpc[a] != self.lpc[b])
    def _q(self, t, I, J, PP, sub=None):
        a, b = t[I], t[J]; key = np.minimum(a, b).astype(np.int64) * self.T + np.maximum(a, b); out = []
        for m in self.masks(a, b):
            if sub is not None: m = m & sub
            kp = np.unique(key[m] * self.NP + PP[m]); _, c = np.unique(kp // self.NP, return_counts=True); out.append(float((c * (c - 1) / 2).sum()))
        return out
    def q(self, t):                                       # same-line all pairs, same-line unrelated, next-line all pairs, next-line unrelated
        return self._q(t, self.PI, self.PJ, self.PP) + (self._q(t, self.NI, self.NJ, self.NPP) if self.nextline else [])
    def qsub(self, t, subs): return [x for sub in subs for x in self._q(t, self.PI, self.PJ, self.PP, sub)]
    def draw(self, rng):
        order2 = np.lexsort((rng.random(self.n), self.strat)); t2 = np.empty_like(self.tok); t2[self.order1] = self.tok[order2]; return t2
    # ---- habits
    def kstat(self, t, Ks):
        a, b = t[self.PI], t[self.PJ]; return np.array([float(K[a, b].sum()) for K in Ks])
    def K_copy(self): return self.near2.astype(np.float32)                                       # same-line pairs within two edits (identical vords included)
    def K_len(self): d = self.lens[:, None] - self.lens[None, :]; return (-(d * d) / 10.0).astype(np.float32)   # minus squared difference in length
    def K_feat(self, name): f = self.ids(FEATURES[name]); return (f[:, None] == f[None, :]).astype(np.float32)
    def sample(self, W, rng, sweeps=40, start=None):
        t = np.ascontiguousarray(self.draw(rng) if start is None else start, dtype=np.int32).copy()
        lib().gibbs(t, self.lstart, self.llen, self.sorder, self.sstart, self.scount, W, self.T, self.n, int(sweeps * self.n), int(rng.integers(1, 2 ** 62))); return t
    def W_of(self, Ks, beta): return np.ascontiguousarray(sum(float(b) * K for b, K in zip(beta, Ks)), dtype=np.float32)
    def fit(self, Ks, rng, iters=12, ns=24, sweeps=40, cap=1.5):
        tgt = self.kstat(self.tok, Ks); beta = np.zeros(len(Ks)); k = len(Ks)
        for it in range(iters):
            W = self.W_of(Ks, beta); Sm = np.array([self.kstat(self.sample(W, rng, sweeps), Ks) for _ in range(ns)]); mean = Sm.mean(0)
            cov = np.atleast_2d(np.cov(Sm.T)) + 1e-9 * np.eye(k); step = np.clip(np.linalg.solve(cov, tgt - mean), -cap, cap); beta = np.clip(beta + (0.8 if it < iters - 4 else 0.5) * step, -8, 8)
        return beta
    def null(self, rng, n=600):
        N0 = np.array([self.q(self.draw(rng)) for _ in range(n)]); real = np.array(self.q(self.tok)); m0, s0 = N0.mean(0), N0.std(0, ddof=1)
        return dict(real=real, mean=m0, sd=s0, z=(real - m0) / s0, p=(1 + (N0 >= real).sum(0)) / (n + 1), n=n)
    def habit(self, Ks, rng, N0, nsamp=300, sweeps=40, beta=None):
        """Fit the dealer to this text's own amount of each habit, deal nsamp texts, and compare the frozen statistics."""
        Sreal = self.kstat(self.tok, Ks); S0 = np.array([self.kstat(self.draw(rng), Ks) for _ in range(200)])
        if beta is None: beta = self.fit(Ks, rng, sweeps=sweeps)
        W = self.W_of(Ks, beta); G, SG = [], []
        for _ in range(nsamp): t = self.sample(W, rng, sweeps); G.append(self.q(t)); SG.append(self.kstat(t, Ks))
        G, SG = np.array(G), np.array(SG); mg, sg = G.mean(0), G.std(0, ddof=1)
        return dict(beta=beta, habit_real=Sreal, habit_null_z=(Sreal - S0.mean(0)) / S0.std(0, ddof=1), habit_fit_miss=(Sreal - SG.mean(0)) / SG.std(0, ddof=1),
                    gen_mean=mg, gen_sd=sg, gen_z=(mg - N0['mean']) / N0['sd'], resid_z=(N0['real'] - mg) / sg, resid_p=(1 + (G >= N0['real']).sum(0)) / (nsamp + 1), nsamp=nsamp)
    # ---- the WIDTH dealer: every line keeps (nearly) the width it has in the text under study
    def line_sums(self, t):
        cs = np.concatenate(([0.0], np.cumsum(self.lens[t]))); out = np.zeros(self.n)
        for pi, s0, m in self.lines: out[s0] = cs[s0 + m] - cs[s0]
        return out
    def width_null(self, bw, rng, nsamp=240, chains=6, burn=150, thin=15, W=None, stat=None, null_start=False):
        """Chains start from the text itself (which meets its own widths exactly); frames and line widths are kept, everything else is dealt."""
        wtar = np.ascontiguousarray(self.line_sums(self.tok), dtype=np.float32); G, dev, moved, X = [], [], [], []; Wp = None if W is None else W.ctypes.data_as(ctypes.c_void_p)
        starts = np.array([s0 for pi, s0, m in self.lines])
        for c in range(chains):
            t = np.ascontiguousarray(self.draw(rng) if null_start else self.tok.copy(), dtype=np.int32); lsum = self.line_sums(t); run = lambda sw: lib().gibbs2(t, self.lstart, self.llen, self.sorder, self.sstart, self.scount, Wp, self.T, self.n, int(sw * self.n), int(rng.integers(1, 2 ** 62)), self.lens32, lsum, wtar, float(bw))
            run(burn)
            for k in range(nsamp // chains):
                run(thin); G.append(self.q(t)); dev.append(float(np.sqrt(np.mean((lsum[starts] - wtar[starts]) ** 2)))); moved.append(float((t != self.tok).mean()))
                if stat is not None: X.append(stat(t))
        G = np.array(G); real = np.array(self.q(self.tok)); mg, sg = G.mean(0), G.std(0, ddof=1)
        out = dict(bw=bw, mean=mg, sd=sg, resid_z=(real - mg) / sg, resid_p=(1 + (G >= real).sum(0)) / (len(G) + 1), rms_dev=float(np.mean(dev)), moved=float(np.mean(moved)), nsamp=len(G), G=G, real=real)
        if stat is not None: out['X'] = np.array(X)
        return out
    def width_anneal(self, bw, rng, nsamp=240, stages=30, sweeps=20, final=100, stat=None):
        """Independent samples: each starts from a fresh random deal (piece null) and the width term is tightened in stages up to bw."""
        wtar = np.ascontiguousarray(self.line_sums(self.tok), dtype=np.float32); G, dev, moved, X = [], [], [], []; starts = np.array([s0 for pi, s0, m in self.lines])
        for k in range(nsamp):
            t = np.ascontiguousarray(self.draw(rng), dtype=np.int32); lsum = self.line_sums(t)
            run = lambda sw, b: lib().gibbs2(t, self.lstart, self.llen, self.sorder, self.sstart, self.scount, None, self.T, self.n, int(sw * self.n), int(rng.integers(1, 2 ** 62)), self.lens32, lsum, wtar, float(b))
            for st in range(1, stages + 1): run(sweeps, bw * (st / stages) ** 2)
            run(final, bw); G.append(self.q(t)); dev.append(float(np.sqrt(np.mean((lsum[starts] - wtar[starts]) ** 2)))); moved.append(float((t != self.tok).mean()))
            if stat is not None: X.append(stat(t))
        G = np.array(G); real = np.array(self.q(self.tok)); mg, sg = G.mean(0), G.std(0, ddof=1)
        out = dict(bw=bw, mean=mg, sd=sg, resid_z=(real - mg) / sg, resid_p=(1 + (G >= real).sum(0)) / (len(G) + 1), rms_dev=float(np.mean(dev)), moved=float(np.mean(moved)), nsamp=len(G), G=G, real=real)
        if stat is not None: out['X'] = np.array(X)
        return out
    # ---- agreement of the vords of a line on a simple feature
    def harmony(self, t, fids):
        a, b = t[self.PI], t[self.PJ]; m_all, m_unr = self.masks(a, b); na, nu = max(int(m_all.sum()), 1), max(int(m_unr.sum()), 1); out = []
        for f in fids:
            ag = f[a] == f[b]; out += [float((ag & m_all).sum()) / na, float((ag & m_unr).sum()) / nu]
        return np.array(out)
def family(real, G, idx=(0, 1)):
    """Residual z of each statistic against the dealt texts G, the largest of them, and its family-wise p from the same deals."""
    idx = list(idx); m, sd = G[:, idx].mean(0), G[:, idx].std(0, ddof=1); z = (real[idx] - m) / sd; zn = (G[:, idx] - m) / sd
    return z, float(z.max()), (1 + int((zn.max(1) >= z.max()).sum())) / (len(G) + 1)
def reading(maxz, fwp): return 'SOMETHING LEFT' if maxz >= 3 and fwp <= 0.01 else 'NOTHING LEFT' if maxz < 2 else 'unclear'
def width_writer(pages, rng, lenfn=len):
    """The simplest line-by-line writer: the page's own vords in random order, written into the page's lines one after another, each line
    taking vords until the next one would overrun the width that line has in the text under study.  Leftover vords go on the last line."""
    out = []
    for p in pages:
        pool = [w for ln in p for w in ln]; rng.shuffle(pool); i = 0; page = []
        for ln in p:
            if i >= len(pool): break
            w = sum(lenfn(x) for x in ln) + len(ln) - 1; line = [pool[i]]; used = lenfn(pool[i]); i += 1
            while i < len(pool) and used + 1 + lenfn(pool[i]) <= w: used += 1 + lenfn(pool[i]); line.append(pool[i]); i += 1
            page.append(line)
        if i < len(pool): page[-1] = page[-1] + pool[i:]
        out.append(page)
    return out
def seq_fill(P, W, rng):
    """Independent planting mechanism (not the Metropolis dealer): lines are filled one after another, left to right, each position taking
    one of the page's unused vords of its own stratum with probability proportional to exp(sum of W against the vords already in the line)."""
    t0 = P.draw(rng); pools = collections.defaultdict(list)
    for i in range(P.n): pools[int(P.strat[i])].append(int(t0[i]))
    t = np.empty(P.n, dtype=np.int32); order = list(range(len(P.lines))); rng.shuffle(order)
    for li in order:
        pi, s0, m = P.lines[li]; placed = []
        for j in range(m):
            pool = pools[int(P.strat[s0 + j])]
            if placed and len(pool) > 1:
                sc = W[np.ix_(pool, placed)].sum(1).astype(np.float64); w = np.exp(sc - sc.max()); k = int(rng.choice(len(pool), p=w / w.sum()))
            else: k = int(rng.integers(len(pool)))
            t[s0 + j] = pool.pop(k); placed.append(int(t[s0 + j]))
    return t
def zl3b_full():
    """ZL3b paragraph lines with flags: paragraph-first ('<%>'), paragraph-final ('<$>') and the segment of the line each vord is in
    (segments are separated by '<->', a drawing that interrupts the line)."""
    sys.path.insert(0, 'ext2/voynich-units/analysis'); import reproduce_selfcitation_control as R
    b = Path('ext2/voynich-units/voynich_decipherment_repro_bundle'); pc = R.load_package(b)[1]; pages = collections.OrderedDict(); bad = 0
    for raw in (b / 'voynich_calibration_sources' / 'ZL3b.txt').read_text(encoding='utf-8', errors='replace').splitlines():
        m = pc.LOCUS_RE.match(raw)
        if not m or m.group(4) != 'P': continue
        body = m.group(5); whole = pc.clean_tokens(body); line, seg = [], []
        for si, part in enumerate(body.split('<->')):
            for w in pc.clean_tokens(part): line.append(w); seg.append(si)
        if line != whole: bad += 1; line, seg = whole, [0] * len(whole)
        if line: pages.setdefault(m.group(1), []).append(dict(v=line, seg=seg, first=body.lstrip().startswith('<%>'), final='<$>' in body))
    return pages, bad
def thirds_of_length(pages):
    n = np.array([len(l) for p in pages for l in p]); q1, q2 = np.quantile(n, [1 / 3, 2 / 3]); return [[0 if len(l) <= q1 else 1 if len(l) <= q2 else 2 for l in p] for p in pages], (float(q1), float(q2))
