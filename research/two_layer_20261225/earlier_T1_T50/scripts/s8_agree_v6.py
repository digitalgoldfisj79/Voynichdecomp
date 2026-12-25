"""AGREE instrument variant 6 (library).
Statistic: concordance excess of the d+final closed class (regex A_RE, fixed 2026-12-21), whole-manuscript scale.
  pair   = (word i, word i+1) in the same physical line
  same   = 1 if final group of word i+1 == final group of word i  (groups N/Y/L/R/O, s7_agree.G5)
  strata = own group x successor-is-line-final x d-word-is-line-initial x section
  C_A    = mean(same) over d-word pairs;  E0 = sum_k w_k p_k, p_k = mean(same) over NON-d pairs in stratum k, w_k = share of d pairs in k
  effect = C_A - E0;  Z = effect / sqrt(sum_k n_k p_k (1-p_k)) * n      (analytic matched-null SD, sampling with replacement)
  cluster check: bootstrap over clusters (VMS quires / ~2,080-token control chunks), B draws, 2.5th percentile of effect
DETECT = Z >= 3 AND cluster-bootstrap 2.5th percentile > 0.
"""
import re
import numpy as np
import s7_agree as A

import os
LEN_STRATA = os.environ.get('AGREE_LEN', '0') == '1'
def lev(a, b):
    if a == b: return 0
    if abs(len(a) - len(b)) > 2: return 3
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]

def build(lines, sections, clusters, is_A=lambda w: bool(A.A_RE.match(w)), fin=A.g5, max_lev=None):
    """lines: list of word lists; sections/clusters: parallel lists of labels (one per line)."""
    G = {'N': 0, 'Y': 1, 'L': 2, 'R': 3, 'O': 4}
    rows = []
    sec_ix = {s: i for i, s in enumerate(sorted(set(sections)))}
    cl_ix = {c: i for i, c in enumerate(sorted(set(clusters), key=str))}
    for L, s, c in zip(lines, sections, clusters):
        n = len(L)
        for j in range(n - 1):
            if max_lev is not None and lev(L[j], L[j + 1]) <= max_lev: continue   # variant 7: drop near-copy pairs
            o, x = G[fin(L[j])], G[fin(L[j + 1])]
            ln = min(len(L[j]), 6) if LEN_STRATA else 0                                # variant 8: own-length stratum
            rows.append((o, x, is_A(L[j]), (j + 2 == n) * 2 + (j == 0) + 4 * ln, sec_ix[s], cl_ix[c]))
    if not rows: return None
    R = np.array(rows, dtype=np.int64)
    return dict(own=R[:, 0], nxt=R[:, 1], isA=R[:, 2].astype(bool), pos=R[:, 3], sec=R[:, 4], cl=R[:, 5], ncl=len(cl_ix))

def _effect(own, nxt, isA, pos, sec):
    key = ((own * 64 + pos) * 64 + sec)
    same = (own == nxt).astype(float)
    kA = key[isA]
    if len(kA) == 0: return np.nan, np.nan, 0
    ks, cnt = np.unique(kA, return_counts=True)
    nonA = ~isA
    # pool rates per stratum (vectorised via sort)
    kN = key[nonA]; sN = same[nonA]
    order = np.argsort(kN); kN, sN = kN[order], sN[order]
    lo = np.searchsorted(kN, ks, 'left'); hi = np.searchsorted(kN, ks, 'right')
    have = hi > lo
    if not have.any(): return np.nan, np.nan, 0
    csum = np.concatenate([[0], np.cumsum(sN)])
    p = np.where(have, (csum[hi] - csum[lo]) / np.maximum(hi - lo, 1), 0)
    keepA = np.isin(kA, ks[have])
    CA = same[isA][keepA].mean()
    w = cnt[have]; pk = p[have]; n = w.sum()
    E0 = (w * pk).sum() / n
    sd = np.sqrt((w * pk * (1 - pk)).sum()) / n
    return CA - E0, sd, int(n)

def score(D, B=500, rng=None):
    rng = rng or np.random.default_rng(0)
    eff, sd, n = _effect(D['own'], D['nxt'], D['isA'], D['pos'], D['sec'])
    Z = eff / sd if sd and sd > 0 else np.nan
    # cluster bootstrap
    cl = D['cl']; ncl = D['ncl']
    idx_by = [np.flatnonzero(cl == c) for c in range(ncl)]
    boots = []
    for _ in range(B):
        pick = rng.integers(0, ncl, ncl)
        ii = np.concatenate([idx_by[c] for c in pick])
        e, _, _ = _effect(D['own'][ii], D['nxt'][ii], D['isA'][ii], D['pos'][ii], D['sec'][ii])
        if not np.isnan(e): boots.append(e)
    boots = np.array(boots)
    lo, hi = (np.percentile(boots, 2.5), np.percentile(boots, 97.5)) if len(boots) else (np.nan, np.nan)
    return dict(n=n, effect=float(eff), sd=float(sd), Z=float(Z), ci_lo=float(lo), ci_hi=float(hi), detect=bool(Z >= 3 and lo > 0))

def chunk_labels(lines, n_parts):
    """Contiguous pseudo-labels by token count (controls: pseudo-sections / pseudo-quires)."""
    tot = sum(map(len, lines)); out = []; t = 0
    for L in lines:
        out.append(min(n_parts - 1, int(t / tot * n_parts))); t += len(L)
    return out
