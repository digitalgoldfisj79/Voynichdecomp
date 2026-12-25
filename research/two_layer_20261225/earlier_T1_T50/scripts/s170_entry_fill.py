"""T29 ENTRY THEN FILL: where in the line do a page's own words and the common stock sit?
A text = list of pages, a page = list of lines, a line = list of words, a word = string; units(w) splits a word.
Scores per word (none depends on its place): OWN, STOCK, ONEOFF, COPY.  PLACE = second half of the interior minus first half (lines of five or more), null = interior shuffled in each line, exact.
PLACEK = the same with place shuffled among words of one page that open with the same unit.  ROOM = change in a line's mean score per extra word, within a page, null = line means shuffled in the page, exact.
Usage: python3 -I s170_entry_fill.py dev | heldout"""
import ctypes, collections, numpy as np, pickle, sys, os, json
os.chdir('/home/claude'); _L = ctypes.CDLL('/home/claude/work/libnear.so'); _I = np.ctypeslib.ndpointer(dtype=np.int32, flags='C_CONTIGUOUS'); _B = np.ctypeslib.ndpointer(dtype=np.uint8, flags='C_CONTIGUOUS'); _L.near_above.argtypes = [_I, _I, _I, _I, ctypes.c_int, ctypes.c_int, _B]
NAMES = ('OWN', 'STOCK', 'ONEOFF', 'COPY')
def perm(w, s, g):
    """observed sum of w*s and its exact mean and variance when s is shuffled inside the groups g (integers)"""
    k = g.max() + 1; m = np.bincount(g, minlength=k).astype(float); W = np.bincount(g, w, k); S = np.bincount(g, s, k); W2 = np.bincount(g, w * w, k); S2 = np.bincount(g, s * s, k); ok = m > 1
    return float((w * s).sum()), float((W[m > 0] * S[m > 0] / m[m > 0]).sum()), float(((W2 - W * W / np.maximum(m, 1))[ok] * (S2 - S * S / np.maximum(m, 1))[ok] / (m[ok] - 1)).sum())
def scores(pages, units):
    toks, lid, pid, idx, nn, lines = [], [], [], [], [], []
    for p, pg in enumerate(pages):
        for l in pg:
            for i, w in enumerate(l): toks.append(w); lid.append(len(lines)); pid.append(p); idx.append(i); nn.append(len(l))
            lines.append((p, len(l)))
    lid, pid, idx, nn = (np.array(x, dtype=np.int32) for x in (lid, pid, idx, nn)); voc = {}; t = np.array([voc.setdefault(w, len(voc)) for w in toks], dtype=np.int32); V, N, P = len(voc), len(t), len(pages)
    tot = np.bincount(t, minlength=V); pk = pid.astype(np.int64) * V + t; lk = lid.astype(np.int64) * V + t; _, ip, cp = np.unique(pk, return_inverse=True, return_counts=True); _, il, cl = np.unique(lk, return_inverse=True, return_counts=True); cpg, cln = cp[ip], cl[il]; npg = np.bincount(pid, minlength=P)[pid]
    out = tot[t] - cpg; rate = (out + .5) / (N - npg + .5 * V); n = npg - nn; own = (cpg - cln > 0).astype(float) - (1 - (1 - rate) ** n); stock = np.log2(rate); one = (tot[t] == 1).astype(float)
    ul = {}; U = [[ul.setdefault(x, len(ul)) for x in units(w)] for w in voc]; seq = [U[x] for x in t]; w0 = np.zeros(N + 1, dtype=np.int32); w0[1:] = np.cumsum([len(s) for s in seq]); flat = np.array([x for s in seq for x in s] or [0], dtype=np.int32); l0 = np.zeros(len(lines) + 1, dtype=np.int32); l0[1:] = np.cumsum([n for _, n in lines]); cop = np.zeros(N, dtype=np.uint8); _L.near_above(flat, w0, l0, np.array([p for p, _ in lines], dtype=np.int32), len(lines), 2, cop)
    first = {}; fk = np.array([first.setdefault(U[x][0] if U[x] else -1, len(first)) for x in t], dtype=np.int64)
    return dict(S=np.stack([own, stock, one, cop.astype(float)]), lid=lid, pid=pid, idx=idx, n=nn, kind=fk, toks=toks, lines=lines)
def measure(pages, units, lastline=None):
    """lastline: set of line numbers left out of ROOM (paragraph-last lines)"""
    A = scores(pages, units); inn = (A['idx'] > 0) & (A['idx'] < A['n'] - 1) & (A['n'] >= 5); x = (A['idx'][inn] - 1) / (A['n'][inn] - 3); early, late = x < .5 - 1e-9, x > .5 + 1e-9; w = np.where(late, 1 / late.sum(), np.where(early, -1 / early.sum(), 0.0)); lid = A['lid'][inn]; pk = A['pid'][inn] * (A['kind'].max() + 1) + A['kind'][inn]; _, pk = np.unique(pk, return_inverse=True); _, lg = np.unique(lid, return_inverse=True); R = {}
    for k, nm in enumerate(NAMES):
        s = A['S'][k][inn]
        for tag, g in (('PLACE', lg), ('PLACEK', pk)):
            o, m, v = perm(w, s, g); R[f'{tag} {nm}'] = (o - m, v ** .5, (o - m) / v ** .5 if v > 0 else 0.0)
        R[f'level {nm}'] = (float(s[early].mean()), float(s[late].mean()))
    m = np.bincount(lg); ln = np.unique(lid); keep = np.array([i not in lastline for i in ln]) if lastline else np.ones(len(ln), bool); L = np.array([A['lines'][i][1] for i in ln], float)[keep]; pg = np.array([A['lines'][i][0] for i in ln])[keep]; _, pg = np.unique(pg, return_inverse=True); c = np.bincount(pg); wl = L - (np.bincount(pg, L) / c)[pg]; den = (wl * wl).sum()
    for k, nm in enumerate(NAMES): sm = (np.bincount(lg, A['S'][k][inn]) / m)[keep]; o, e, v = perm(wl / den, sm, pg); R[f'ROOM {nm}'] = (o - e, v ** .5, (o - e) / v ** .5 if v > 0 else 0.0)
    R['interior words'] = int(inn.sum()); R['lines'] = int(len(ln)); return R
# ------------------------------------------------------------------ known answers made from real text
def rewrap(pages, rg):
    W = [w for p in pages for l in p for w in l]; n = [len(l) for p in pages for l in p]; rg.shuffle(n); o = int(rg.integers(len(W))); W = W[o:] + W[:o]; out, k, j = [], 0, 0
    for p in pages:
        q = []
        for _ in p: q.append(W[k:k + n[j]]); k += n[j]; j += 1
        out.append(q)
    return out
def shuffle_inside(pages, rg): return [[[l[0]] + [l[1:-1][i] for i in rg.permutation(len(l) - 2)] + [l[-1]] if len(l) > 3 else list(l) for l in p] for p in pages]
def fill(pages, rg, kind, share, side, units, joiner=''.join):
    """words beyond the fourth place (side late) or before the fourth from the end (side early) replaced in a share of the lines of six or more; first and last words stay"""
    c = collections.Counter(w for p in pages for l in p for w in l).most_common(50); ty = [w for w, _ in c]; pr = np.array([n for _, n in c], float); pr /= pr.sum(); al = collections.Counter(x for p in pages for l in p for w in l for x in units(w)); av = list(al); ap = np.array([al[a] for a in av], float); ap /= ap.sum(); out = []
    for p in pages:
        q = []
        for l in p:
            l = list(l); n = len(l)
            if n >= 6 and rg.random() < share:
                for i in (range(4, n - 1) if side == 'late' else range(1, n - 4)):
                    if kind == 'stock': l[i] = ty[rg.choice(50, p=pr)]
                    else:
                        src = [w for k in q[-2:] for w in k] or l[:1]; u = list(units(src[rg.integers(len(src))]))
                        if rg.random() < .5 and u: j = int(rg.integers(len(u))); u[j] = av[rg.choice(len(av), p=ap)]
                        l[i] = joiner(u)
            q.append(l)
        out.append(q)
    return out
KEYS = [f'{t} {n}' for t in ('PLACE', 'PLACEK', 'ROOM') for n in NAMES]
def phase1(name, pages, seed, reps=40):
    rg = np.random.default_rng(seed); letters = lambda w: list(w); print(f'\n== {name}: {len(pages)} pages, {sum(map(len, pages))} lines'); OUT = {}
    def show(tag, runs): z = {k: [r[k][2] for r in runs] for k in KEYS}; OUT[tag] = z; print(f'  {tag:34s} ' + ' '.join(f'{k.replace("PLACE", "PL").replace("ROOM", "RM")[:8]}:{np.mean(z[k]):+6.1f}({np.std(z[k]):.1f})' for k in KEYS)); return z
    z = show('rewrapped (no answer)', [measure(rewrap(pages, rg), letters) for _ in range(reps)]); print('      largest of', reps * len(KEYS), 'z:', round(max(abs(v) for k in KEYS for v in z[k]), 2), '| over 3:', sum(abs(v) >= 3 for k in KEYS for v in z[k]))
    for kind in ('stock', 'copy'):
        for share in (1.0, .5, .25, .1): show(f'{kind} late, {share:.0%} of lines', [measure(fill(rewrap(pages, rg), rg, kind, share, 'late', letters), letters) for _ in range(8)])
        show(f'{kind} early, 50% of lines', [measure(fill(rewrap(pages, rg), rg, kind, .5, 'early', letters), letters) for _ in range(8)])
    return OUT
if __name__ == '__main__':
    T = pickle.load(open('work/T28_texts.pkl', 'rb'))['T']; mode = sys.argv[1]
    if mode == 'dev': json.dump({'Macer': phase1('Macer (development)', T['GEO Macer, verse herbal']['blocks'], 29)}, open('work/T29_dev.json', 'w'))
    if mode == 'heldout': json.dump({k: phase1(k + ' (held out)', T[k]['blocks'], 30 + i) for i, k in enumerate(('GEO Judocus prose 1425', 'ENI Enikel Weltchronik 1397'))}, open('work/T29_heldout.json', 'w'))
