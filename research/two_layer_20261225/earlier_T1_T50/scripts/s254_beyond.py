"""T35 stages 3 and 4 for everything beyond the junction.  Sets: right vords on the same page after the same last glyph with the same opening.  Score = sum of w_k x (held-out log ratio of a part of the vord d places before with a part of this vord).
Strength t = a + g (P_d - mean P_d): P_d = chance of at least one dip between the two vords.  b = g / a: 0 = a dip does nothing.  A full loss at every real dip is read off the planted runs.
Links: C = every part after every part of the vord before; Dtall = tall sign, 1 to 6 back; Dall = every part like with like, 1 to 6 back; ALL = C and Dall together.
Usage: python3 s254_beyond.py power | real"""
import sys, math; MODEB = sys.argv[1] if len(sys.argv) > 1 else 'none'; exec(compile(open('/home/claude/scripts/s251_memory.py').read().rsplit("if __name__ ==", 1)[0], 's251', 'exec'), globals())
NAIVE = 'naive' in sys.argv; TAGN = '_naive' if NAIVE else ''
if NAIVE:                                                                       # plain characters instead of the parts of the vord: first one, first two, last one, last two, last three
    PARTS = ['first1', 'first2', 'last1', 'last2', 'last3', 'length']
    def cut(u): w = ''.join(u); return dict(first1=w[:1], first2=w[:2], last1=w[-1:], last2=w[-2:], last3=w[-3:], length=str(min(len(w), 9)), opening=u[0])
D_ = 6; INSIDE = .08; RP = [a for a in PARTS if a not in ('opening', 'first1')]; LINKS = {'C': [(a, 1, b) for a in PARTS for b in RP], **({} if NAIVE else {'Dtall': [('tall', d, 'tall') for d in range(1, 7)]}), 'Dall': [(a, d, a) for d in range(1, 7) for a in RP]}; LINKS['ALL'] = LINKS['C'] + [k for k in LINKS['Dall'] if k[1] > 1]
class Beyond:
    def __init__(s):
        X, H = history(); s.X, s.H = X, H; s.pg = np.array([x['pg'] for x in X], dtype=object); PR = [cut(x['R']) for x in X]; l = rare([x['L'][-1] for x in X], 40); O = rare([p['opening'] for p in PR], 40); s.held = np.array([f'{a}|{b}' for a, b in zip(l, O)], dtype=object); s.PR = {a: rare([p[a] for p in PR], 40) for a in RP}; s.B = sets_of(s.pg, s.held); s.T = {}; place = np.array([f"{min(x['i'], 6)}" for x in X], dtype=object); end = np.array([f"{min(x['n'] - x['i'], 4)}" for x in X], dtype=object); s.e = np.clip([x['e'] for x in X], -1, 1.5); s.base = [Tab(s.pg, v, s.PR[r], s.held) for v in (place, end) for r in RP]; s.own = dict.fromkeys([('last1', 'y'), ('last1', 'n'), ('last1', 'l'), ('last1', 'r'), ('length', '4'), ('length', '5')] if NAIVE else [('tall', 'k'), ('tall', 't'), ('tall', '-'), ('bench', '-'), ('es', '0'), ('es', '1')]); s.own = np.array([[float(s.PR[a][i] == v) for a, v in s.own] for i in range(len(X))])
    def tab(s, a, d, b):
        """table of part a, d back, against part b; rows without such a vord score 0"""
        if (a, d, b) not in s.T:
            has = np.array([h[d - 1] is not None for h in s.H]); v = np.full(len(s.H), '.', dtype=object); v[has] = rare([h[d - 1][a] for h in s.H if h[d - 1] is not None], 40); t = Tab(s.pg[has], v[has], s.PR[b][has], s.held[has]); A = {x: i for i, x in enumerate(sorted(set(v[has])))}; Bx = {x: i for i, x in enumerate(sorted(set(s.PR[b][has])))}; W = {p: np.pad(m, ((0, 1), (0, 1))) for p, m in t.W.items()}; s.T[a, d, b] = (W, np.array([A.get(x, len(A)) for x in v]), np.array([Bx.get(x, len(Bx)) for x in s.PR[b]]))
        return s.T[a, d, b]
    def arrays(s, keys): return [np.stack([s.tab(*k)[0][p][s.tab(*k)[1][ix]][:, s.tab(*k)[2][ix]] for k in keys], 2) for p, ix in s.B]
    def basearr(s): return [np.stack([t.W[p][t.a[ix]][:, t.b[ix]] for t in s.base], 2) for p, ix in s.B]
def between6(X, ch):
    """chance of a dip between this vord and the one d back, from the chances at the spaces"""
    mean = float(np.mean(list(ch.values()))); K = pickle.load(open('work/T33_inkkey_nodraw.pkl', 'rb')); by = {(k['f'], k['line'], k['i']): int(i) for i, k in K.items()}; Q = np.array([[ch.get(by.get((x['pg'], x['line'], x['i'] - m), -1), mean) for m in range(D_)] for x in X]); return Q
def Pof(Q): return 1 - np.cumprod(1 - Q, 1) * (1 - INSIDE) ** np.arange(1, D_ + 1)
def cl(blocks, terms, off, lam, sel, b0):
    """conditional logit; terms = list of arrays (per block n x n x q), off = offsets, sel = index of the vord written (defaults to the real one); returns beta, gradient by page, information"""
    b = b0.copy(); q = len(b)
    def parts(b):
        G = collections.defaultdict(lambda: np.zeros(q)); H = np.diag(lam).astype(float)
        for k, (p, ix) in enumerate(blocks): M = terms[k]; u = M @ b + off[k]; w = np.exp(u - u.max(1, keepdims=True)); w /= w.sum(1, keepdims=True); m = np.einsum('ij,ijk->ik', w, M); d = M[np.arange(len(ix)), sel[k]]; G[p] += (d - m).sum(0); H += np.einsum('ij,ijk,ijl->kl', w, M, M) - m.T @ m
        return G, H
    for _ in range(25):
        G, H = parts(b); s_ = np.linalg.solve(H + 1e-9 * np.eye(q), sum(G.values()) - lam * (b - b0 * 0)); b += np.clip(s_, -.7, .7)
        if np.abs(s_).max() < 1e-5: break
    G, H = parts(b); g = np.array(list(G.values())); I = np.linalg.inv(H + 1e-9 * np.eye(q)); return b, np.sqrt(np.diag(I @ (g.T @ g) @ I))
def setup(Z, keys, ch):
    """weights of the parts, fitted without any dip; score arrays by lag"""
    M = Z.arrays(keys); Bs = Z.basearr(); nk = len(keys); full = [np.concatenate([m, c], 2) for m, c in zip(M, Bs)]; real = [np.arange(len(ix)) for _, ix in Z.B]; w, _ = cl(Z.B, full, [0.] * len(M), np.full(nk + Bs[0].shape[2], 5.), real, np.zeros(nk + Bs[0].shape[2])); lagS = [np.stack([(m[:, :, [i for i, k in enumerate(keys) if k[1] == d]] @ w[[i for i, k in enumerate(keys) if k[1] == d]]) if any(k[1] == d for k in keys) else np.zeros(m.shape[:2]) for d in range(1, D_ + 1)], 2) for m in M]; off = [c @ w[nk:] for c in Bs]; return lagS, off, w[:nk], real
def slope(Z, lagS, off, sel, Q):
    P = Pof(Q); Pc = P - P.mean(0); q = Q[:, 0] - Q[:, 0].mean(); T_ = []
    for (p, ix), L in zip(Z.B, lagS): own = Z.own[ix]; T_.append(np.concatenate([L.sum(2)[:, :, None], (L * Pc[ix][:, None, :]).sum(2)[:, :, None], (L[:, :, 0] * Z.e[ix][:, None])[:, :, None], q[ix][:, None, None] * own[None, :, :]], 2))
    b, se = cl(Z.B, T_, off, np.r_[1e-6, 1e-6, 1., np.full(Z.own.shape[1], 1.)], sel, np.r_[1., np.zeros(2 + Z.own.shape[1])]); return b[1] / b[0], se[1] / b[0], b[0]
def deal(Z, Q0, by, rg):
    """chances dealt afresh inside the page (each space keeps one chance wherever it is used)"""
    return by[rg.permutation(len(by))]
if __name__ == '__main__':
    CH = pickle.load(open('work/T35/chance.pkl', 'rb')); rg = np.random.default_rng(3540); Z = Beyond(); OUT = {}; NR = next((int(a) for a in sys.argv[2:] if a.isdigit()), 12); K = pickle.load(open('work/T33_inkkey_nodraw.pkl', 'rb')); pgof = {int(i): k['f'] for i, k in K.items()}
    print(len(Z.X), 'spaces in', len(Z.B), 'sets of two or more')
    if MODEB == 'power':
        for link in LINKS:
            for nm in ('T34', 'new'):
                if nm == 'new' and link != 'ALL': continue
                ch = CH[nm]; lagS, off, w, real = setup(Z, LINKS[link], ch); byp = collections.defaultdict(list); [byp[pgof[i]].append(i) for i in ch]
                for b in (0., -.5, -1.):
                    V = []
                    for _ in range(NR):
                        c2 = {}; [c2.update(zip(v, np.array([ch[i] for i in v])[rg.permutation(len(v))])) for v in byp.values()]; Q = between6(Z.X, c2); dip = rg.random(Q.shape) < Q; ins = rg.random(Q.shape) < INSIDE; cutd = (np.cumsum(dip | ins, 1) > 0).astype(float); mb = 1 + b * Pof(Q).mean(0); sel = []
                        for (p, ix), L, o in zip(Z.B, lagS, off): u = (L * ((1 + b * cutd[ix]) / np.maximum(mb, .15))[:, None, :]).sum(2) + o; g = u + rg.gumbel(size=u.shape); sel.append(g.argmax(1))
                        V.append(slope(Z, lagS, off, sel, Q)[0])
                    OUT[f'{link} {nm} {b}'] = [float(np.mean(V)), float(np.std(V))]; print(f'   {link:6s} {nm:4s} planted loss {b:+.1f}: slope over strength {np.mean(V):+.2f} (SD {np.std(V):.2f})', flush=True)
                z0, z1 = OUT[f'{link} {nm} 0.0'], OUT[f'{link} {nm} -1.0']; print(f'      full loss against none: {(z0[0] - z1[0]) / max(z0[1], z1[1]):.1f} SD apart', flush=True)
        json.dump(OUT, open(f'work/T35/beyond_power{TAGN}.json', 'w'), indent=1)

    def share(bc, pbar): return bc / (1 - bc * pbar)                                        # slope over mean strength -> share lost at a real dip
    def weightP(lagS, Q, blocks):
        """mean chance of a dip between, weighted by what each distance adds to the score"""
        v = np.zeros(D_); P = Pof(Q)
        for (p, ix), L in zip(blocks, lagS): v += (L - L.mean(1, keepdims=True)).var(1).sum(0)
        return float((v / v.sum()) @ P.mean(0))
    def shifted(X, ch, how):
        """placebo: as many spaces just after the later vord, or just before the earlier one"""
        mean = float(np.mean(list(ch.values()))); K_ = pickle.load(open('work/T33_inkkey_nodraw.pkl', 'rb')); by = {(k['f'], k['line'], k['i']): int(i) for i, k in K_.items()}; g = lambda x, i: ch.get(by.get((x['pg'], x['line'], i), -1), mean); out = []
        for x in X: out.append([1 - np.prod([1 - g(x, x['i'] + (m + 1 if how == 'later' else -d - m)) for m in range(d)]) * (1 - INSIDE) ** d for d in range(1, D_ + 1)])
        return np.array(out)
    def slopeP(Z, lagS, off, sel, P, q, rows=None):
        """as slope(), with any table of chances; rows = only these pages"""
        Pc = P - P.mean(0); q = q - q.mean(); keep = [k for k, (p, ix) in enumerate(Z.B) if rows is None or p in rows]; T_ = [np.concatenate([lagS[k].sum(2)[:, :, None], (lagS[k] * Pc[Z.B[k][1]][:, None, :]).sum(2)[:, :, None], (lagS[k][:, :, 0] * Z.e[Z.B[k][1]][:, None])[:, :, None], q[Z.B[k][1]][:, None, None] * Z.own[Z.B[k][1]][None, :, :]], 2) for k in keep]; b, se = cl([Z.B[k] for k in keep], T_, [off[k] for k in keep], np.r_[1e-6, 1e-6, 1., np.full(Z.own.shape[1], 1.)], [sel[k] for k in keep], np.r_[1., np.zeros(2 + Z.own.shape[1])]); return b[1] / b[0], se[1] / b[0], b[0]
    if MODEB in ('real', 'dry'):
        byp = collections.defaultdict(list); hand = {x['pg']: x['H'] for x in Z.X}; [byp[pgof[i]].append(i) for i in CH['T34']]; mix = lambda ch: {k: v for g in byp.values() for k, v in zip(g, np.array([ch[i] for i in g])[rg.permutation(len(g))])}
        if MODEB == 'dry': CH = {k: mix(v) if k != 'away' else mix(v) for k, v in CH.items() if set(v) >= set(CH['T34'])}
        for link in LINKS:
            lagS, off, w, real = setup(Z, LINKS[link], None)
            def say(nm, r, pb): sh = share(r[0], pb); lo, hi = share(r[0] - 1.96 * r[1], pb), share(r[0] + 1.96 * r[1], pb); OUT[f'{link} | {nm}'] = [*map(float, r), pb, sh, lo, hi]; print(f'   {link:6s} {nm:44s} slope {r[0]:+.2f} (SE {r[1]:.2f}) -> share lost at a dip {sh:+.2f} (95% {lo:+.2f} to {hi:+.2f}); strength {r[2]:.2f}', flush=True)
            Q = between6(Z.X, CH['T34']); pb = weightP(lagS, Q, Z.B); say('T34 reading (MAIN)', slopeP(Z, lagS, off, real, Pof(Q), Q[:, 0]), pb); nul = []
            for _ in range(20): q = between6(Z.X, mix(CH['T34'])); nul.append(slopeP(Z, lagS, off, real, Pof(q), q[:, 0])[0])
            OUT[f'{link} | dealt at random'] = [float(np.mean(nul)), float(np.std(nul))]; print(f'   {link:6s} {"chances dealt afresh inside the page":44s} slope {np.mean(nul):+.2f} (SD {np.std(nul):.2f})', flush=True)
            for nm in ('new', 'away', 'T34 all labels', 'new all labels', 'away all labels'):
                if nm in CH: q = between6(Z.X, CH[nm]); say(nm + ' (side)', slopeP(Z, lagS, off, real, Pof(q), q[:, 0]), weightP(lagS, q, Z.B))
            for how in ('later', 'earlier'): P = shifted(Z.X, CH['T34'], how); say(f'placebo, spaces just {how}', slopeP(Z, lagS, off, real, P, P[:, 0]), pb)
            for h in (2, 3): say(f'hand {h} only', slopeP(Z, lagS, off, real, Pof(Q), Q[:, 0], {p for p, a in hand.items() if a == str(h)}), pb)
        json.dump(OUT, open(f'work/T35/beyond_{MODEB}{TAGN}.json', 'w'), indent=1)
