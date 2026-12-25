"""AGREE instrument variant 9.
Variant 7 statistic (matched concordance excess of d+final words; strata own group x position x section; pairs within line;
near-copy pairs, Levenshtein <= 2, dropped on both sides), now CALIBRATED against a position-preserving within-section shuffle:
  b    = mean effect over S shuffles (words permuted among tokens of the same section and the same line-position class:
         first / middle / last), line lengths kept;  sd_s = SD of those shuffle effects
  Z    = (effect - b) / (sd_s * sqrt(1 + 1/S))
  cluster check: bootstrap over clusters (VMS quires / ~2,080-token control chunks), 2.5th pct of (effect* - b) > 0
DETECT = Z >= 3 AND cluster check.
The shuffle keeps word inventory, position classes and section, and destroys adjacency; this removes the filter bias of variant 7.
"""
import random
import numpy as np
from rapidfuzz.distance import Levenshtein
import s7_agree as A
import s8_agree_v6 as V6

G = {'N': 0, 'Y': 1, 'L': 2, 'R': 3, 'O': 4}

import os
WINDOW = int(os.environ.get('AGREE_WINDOW', '1'))     # variant 10: 2 = also pair word i with word i+2
LENS = os.environ.get('AGREE_LENS', '0') == '1'       # variant 11: own-word length stratum (2,3,4,5,6+)
def build(lines, sec, cl, max_lev=2):
    rows = []
    for L, s, c in zip(lines, sec, cl):
        n = len(L)
        for j in range(n - 1):
            for d in range(1, WINDOW + 1):
                k = j + d
                if k >= n: break
                if Levenshtein.distance(L[j], L[k], score_cutoff=max_lev) <= max_lev: continue
                rows.append((G[A.g5(L[j])], G[A.g5(L[k])], bool(A.A_RE.match(L[j])), (k + 1 == n) * 2 + (j == 0) + 4 * (d - 1) + (8 * (min(max(len(L[j]), 2), 6) - 2) if LENS else 0), s, c))
    R = np.array(rows, dtype=np.int64)
    return dict(own=R[:, 0], nxt=R[:, 1], isA=R[:, 2].astype(bool), pos=R[:, 3], sec=R[:, 4], cl=R[:, 5])

def shuffle_pos_sec(lines, sec, rng):
    cls = lambda j, n: 0 if j == 0 else (2 if j == n - 1 else 1)
    buckets = {}
    for L, s in zip(lines, sec):
        for j, w in enumerate(L): buckets.setdefault((s, cls(j, len(L))), []).append(w)
    for b in buckets.values(): rng.shuffle(b)
    it = {k: iter(v) for k, v in buckets.items()}
    return [[next(it[(s, cls(j, len(L)))]) for j in range(len(L))] for L, s in zip(lines, sec)]

def score(lines, sec, cl, S=20, B=300, seed=0):
    rng = random.Random(seed); nrng = np.random.default_rng(seed)
    sec_ix = {s: i for i, s in enumerate(sorted(set(sec), key=str))}; cl_ix = {c: i for i, c in enumerate(sorted(set(cl), key=str))}
    si = [sec_ix[s] for s in sec]; ci = [cl_ix[c] for c in cl]
    D = build(lines, si, ci)
    eff, _, n = V6._effect(D['own'], D['nxt'], D['isA'], D['pos'], D['sec'])
    sh = []
    for _ in range(S):
        Ds = build(shuffle_pos_sec(lines, si, rng), si, ci)
        e, _, _ = V6._effect(Ds['own'], Ds['nxt'], Ds['isA'], Ds['pos'], Ds['sec'])
        if not np.isnan(e): sh.append(e)
    sh = np.array(sh); b = sh.mean(); sds = sh.std(ddof=1)
    Z = (eff - b) / (sds * np.sqrt(1 + 1 / len(sh)))
    ncl = len(cl_ix); idx_by = [np.flatnonzero(D['cl'] == c) for c in range(ncl)]; boots = []
    for _ in range(B):
        ii = np.concatenate([idx_by[c] for c in nrng.integers(0, ncl, ncl)])
        e, _, _ = V6._effect(D['own'][ii], D['nxt'][ii], D['isA'][ii], D['pos'][ii], D['sec'][ii])
        if not np.isnan(e): boots.append(e - b)
    lo = float(np.percentile(boots, 2.5)) if boots else float('nan')
    return dict(n=n, effect=float(eff), base=float(b), sd_shuf=float(sds), excess=float(eff - b), Z=float(Z), ci_lo=lo, detect=bool(Z >= 3 and lo > 0))
