"""AGREE instrument v2 (library). Question: do the d+single-final words predict the ENDING of the next word
more strongly than ordinary words with the SAME ending do?  (German articles do, through agreement.)

Statistic (matched excess):
  A-pairs  = (final_i, final_{i+1}) for every token i in the closed class A with a successor in the same line.
  MI_A     = plug-in mutual information of A-pairs.
  Matched  = R draws; each draw takes, for every A-pair with own final f, one random NON-A pair with own final f
             (with replacement), and computes the same MI.  Same n, same own-final marginal.
  effect   = MI_A - mean(matched);  Z = effect / sd(matched).
Echo (adjacent words sharing endings) raises A and matched alike, so it cancels; only A-SPECIFIC dependence survives.
"""
import re, math, random
import numpy as np

A_RE = re.compile(r'^d(aiin|ain|y|ar|al|ol|am|or)$')          # fixed 2026-12-21 before any VMS agreement statistic was seen
V_FINALS = ('aiin', 'ain', 'iin', 'in', 'dy', 'y', 'ol', 'al', 'l', 'or', 'ar', 'r', 'am', 'm', 's', 'o', 'd')
def v_final(w):
    for f in V_FINALS:
        if w.endswith(f): return f
    return 'other'
def v_split(w):
    f = v_final(w)
    return (w[:-len(f)], f) if f != 'other' else (w, '')

def pairs_from_lines(lines, is_A=lambda w: bool(A_RE.match(w)), fin=v_final, within_line=True):
    """Return arrays: own final idx, next final idx, isA flag."""
    seqs = lines if within_line else [[w for L in lines for w in L]]
    own, nxt, a = [], [], []
    for L in seqs:
        for x, y in zip(L, L[1:]):
            own.append(fin(x)); nxt.append(fin(y)); a.append(is_A(x))
    cats = sorted(set(own) | set(nxt)); ix = {c: i for i, c in enumerate(cats)}
    return np.array([ix[c] for c in own]), np.array([ix[c] for c in nxt]), np.array(a, bool), cats

def mi(o, n, K):
    J = np.bincount(o * K + n, minlength=K * K).astype(float).reshape(K, K)
    N = J.sum()
    if N == 0: return 0.0
    P = J / N; po = P.sum(1, keepdims=True); pn = P.sum(0, keepdims=True)
    nz = P > 0
    return float((P[nz] * np.log2(P[nz] / (po @ pn)[nz])).sum())

def matched_excess(own, nxt, isA, K, R=500, rng=None):
    rng = rng or np.random.default_rng(0)
    oA, nA = own[isA], nxt[isA]
    m_real = mi(oA, nA, K)
    pools = {f: np.flatnonzero((~isA) & (own == f)) for f in np.unique(oA)}
    need = {f: int((oA == f).sum()) for f in pools}
    if any(len(p) == 0 for p in pools.values()):
        return dict(n=int(isA.sum()), mi=m_real, mu=float('nan'), sd=float('nan'), effect=float('nan'), Z=float('nan'), note='empty pool')
    nulls = np.empty(R)
    for r in range(R):
        idx = np.concatenate([rng.choice(pools[f], need[f], replace=True) for f in pools])
        nulls[r] = mi(own[idx], nxt[idx], K)
    mu, sd = nulls.mean(), nulls.std(ddof=1)
    return dict(n=int(isA.sum()), mi=m_real, mu=float(mu), sd=float(sd), effect=float(m_real - mu), Z=float((m_real - mu) / sd))

def run(lines, R=500, seed=0, **kw):
    o, n, a, cats = pairs_from_lines(lines, **kw)
    return matched_excess(o, n, a, len(cats), R, np.random.default_rng(seed))

# ---------------- negatives ----------------
def line_shuffle(lines, rng):
    return [rng.sample(L, len(L)) for L in lines]

def echo(lines, p, rng):
    """Copy word i's final onto word i+1 with probability p (uniform echo, no article-specific rule)."""
    out = []
    for L in lines:
        M = list(L)
        for j in range(1, len(M)):
            if rng.random() < p:
                s1, f1 = v_split(M[j - 1]); s2, f2 = v_split(M[j])
                if f1 and s2: M[j] = s2 + f1
        out.append(M)
    return out

SUBS = [('ch', 'sh'), ('k', 't'), ('t', 'p'), ('k', 'f'), ('e', 'ee'), ('o', 'a'), ('aiin', 'ain'), ('ar', 'al'), ('ol', 'or'), ('y', 'dy'), ('d', 's'), ('r', 'l')]
PREF = ['qo', 'o', 'y', 'd', 'ch', 'sh', '']
def self_citation(seed_lines, n_tokens, rng, line_len=8, p_window=0.6, p_mod=0.5, p_seed=0.03):
    """Timm-Schinner-type generator: each word copies a recent word (window or previous line), then mutates it."""
    seed_words = [w for L in seed_lines for w in L]
    out, cur, prev = [], [], rng.choice(seed_lines)
    total = 0
    while total < n_tokens:
        hist = [w for L in out[-2:] for w in L] + cur
        if not hist or rng.random() < p_seed:
            w = rng.choice(seed_words)
        elif rng.random() < p_window:
            w = rng.choice(hist[-10:])
        else:
            pos = min(len(cur), len(prev) - 1); j = max(0, min(len(prev) - 1, pos + rng.choice((-1, 0, 1))))
            w = prev[j]
        k = 0
        while rng.random() < p_mod and k < 3:
            k += 1
            if rng.random() < 0.25:
                s, f = v_split(w); pre = next((p for p in PREF if p and s.startswith(p)), '')
                w = rng.choice(PREF) + s[len(pre):] + f
            else:
                a, b = rng.choice(SUBS)
                if rng.random() < 0.5: a, b = b, a
                if a in w:
                    i = [m.start() for m in re.finditer(re.escape(a), w)]; i = rng.choice(i)
                    w = w[:i] + b + w[i + len(a):]
        w = w or rng.choice(seed_words)
        cur.append(w); total += 1
        if len(cur) >= line_len + rng.choice((-2, -1, 0, 1, 2)):
            out.append(cur); prev = cur; cur = []
    if cur: out.append(cur)
    return out

# ---------------- planting (power, used in Phase 2 on the VMS) ----------------
def plant(lines, pi, rng, agree_map=None):
    """Destroy any existing A-specific dependence (permute A-successor finals among A tokens), then with prob pi
    set the successor's final to agree_map[A form] (default: echo of the A word's own final, as German den -> -en)."""
    # step 1: collect A-successor slots and permute their finals among themselves
    slots = [(li, j) for li, L in enumerate(lines) for j in range(len(L) - 1) if A_RE.match(L[j])]
    M = [list(L) for L in lines]
    fins = [v_split(M[li][j + 1])[1] for li, j in slots]
    rng.shuffle(fins)
    for (li, j), f in zip(slots, fins):
        s, f0 = v_split(M[li][j + 1])
        if f0 and f and s: M[li][j + 1] = s + f
    for li, j in slots:
        if rng.random() < pi:
            form = M[li][j]; s, f0 = v_split(M[li][j + 1])
            tgt = (agree_map or {}).get(form, v_final(form))
            if f0 and s: M[li][j + 1] = s + tgt
    return M

# ---------------- variant 3: collapsed final groups (fewer cells, more power) ----------------
G5 = {'aiin': 'N', 'ain': 'N', 'iin': 'N', 'in': 'N', 'y': 'Y', 'dy': 'Y', 'ol': 'L', 'al': 'L', 'l': 'L', 'or': 'R', 'ar': 'R', 'r': 'R'}
def g5(w): return G5.get(v_final(w), 'O')

# ---------------- variant 4: position-stratified matching + clean negatives ----------------
def pairs_pos(lines, is_A=lambda w: bool(A_RE.match(w)), fin=g5):
    own, nxt, a, st = [], [], [], []
    for L in lines:
        for j, (x, y) in enumerate(zip(L, L[1:])):
            own.append(fin(x)); nxt.append(fin(y)); a.append(is_A(x)); st.append((j + 2 == len(L)) * 2 + (j == 0))
    cats = sorted(set(own) | set(nxt)); ix = {c: i for i, c in enumerate(cats)}
    return np.array([ix[c] for c in own]), np.array([ix[c] for c in nxt]), np.array(a, bool), np.array(st), cats

def matched_excess_pos(own, nxt, isA, st, K, R=300, rng=None):
    rng = rng or np.random.default_rng(0)
    key = own * 4 + st
    oA, nA, kA = own[isA], nxt[isA], key[isA]
    m_real = mi(oA, nA, K)
    strata = np.unique(kA)
    pools = {k: np.flatnonzero((~isA) & (key == k)) for k in strata}
    need = {k: int((kA == k).sum()) for k in strata}
    # strata with an empty non-A pool are dropped from BOTH sides
    keep = [k for k in strata if len(pools[k])]
    if len(keep) < len(strata):
        m = np.isin(kA, keep); oA, nA = oA[m], nA[m]; m_real = mi(oA, nA, K)
    nulls = np.empty(R)
    for r in range(R):
        idx = np.concatenate([rng.choice(pools[k], need[k], replace=True) for k in keep])
        nulls[r] = mi(own[idx], nxt[idx], K)
    mu, sd = nulls.mean(), nulls.std(ddof=1)
    return dict(n=int(len(oA)), mi=m_real, mu=float(mu), sd=float(sd), effect=float(m_real - mu), Z=float((m_real - mu) / sd))

def run4(lines, R=300, seed=0, **kw):
    o, n, a, st, cats = pairs_pos(lines, **kw)
    return matched_excess_pos(o, n, a, st, len(cats), R, np.random.default_rng(seed))

def global_shuffle(lines, rng):
    flat = [w for L in lines for w in L]; rng.shuffle(flat); out = []; i = 0
    for L in lines: out.append(flat[i:i + len(L)]); i += len(L)
    return out

def position_shuffle(lines, rng):
    cls = lambda j, n: 0 if j == 0 else (2 if j == n - 1 else 1)
    buckets = {0: [], 1: [], 2: []}
    for L in lines:
        for j, w in enumerate(L): buckets[cls(j, len(L))].append(w)
    for b in buckets.values(): rng.shuffle(b)
    it = {k: iter(v) for k, v in buckets.items()}
    return [[next(it[cls(j, len(L))]) for j in range(len(L))] for L in lines]

def positional(lines, rng, p_end=0.5, p_start=0.5):
    """Impose VMS-like line effects: line-final endings pulled to dy/am/y, line-initial gallows."""
    out = []
    for L in lines:
        M = list(L)
        if M and rng.random() < p_end:
            s, f = v_split(M[-1])
            if s: M[-1] = s + rng.choice(('dy', 'am', 'y'))
        if M and rng.random() < p_start and M[0][:1] not in 'ptkf':
            M[0] = rng.choice(('p', 't', 'k')) + M[0]
        out.append(M)
    return out

# ---------------- variant 5: directional concordance excess ----------------
def concord_excess(own, nxt, isA, st, R=300, rng=None):
    rng = rng or np.random.default_rng(0)
    key = own * 4 + st; same = (own == nxt).astype(float)
    kA = key[isA]; strata = np.unique(kA)
    pools = {k: np.flatnonzero((~isA) & (key == k)) for k in strata}
    keep = [k for k in strata if len(pools[k])]
    mA = isA.copy(); mA[isA] = np.isin(kA, keep)
    C_A = same[mA].mean() if mA.any() else float('nan')
    need = {k: int((key[mA] == k).sum()) for k in keep}
    nulls = np.empty(R)
    for r in range(R):
        idx = np.concatenate([rng.choice(pools[k], need[k], replace=True) for k in keep])
        nulls[r] = same[idx].mean()
    mu, sd = nulls.mean(), nulls.std(ddof=1)
    return dict(n=int(mA.sum()), C=float(C_A), mu=float(mu), sd=float(sd), effect=float(C_A - mu), Z=float((C_A - mu) / sd))
def run5(lines, R=300, seed=0, **kw):
    o, n, a, st, cats = pairs_pos(lines, **kw)
    return concord_excess(o, n, a, st, R, np.random.default_rng(seed))
