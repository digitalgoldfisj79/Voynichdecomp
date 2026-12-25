"""T30 ONE RULE: chains with no place in them, started from each line's real first vord; how much of the slope do they make?
Lines = list of (page, [units per vord]).  Usage: python3 s176_chain.py dev | heldout | real"""
import sys, os, json, pickle, collections, numpy as np
sys.path.insert(0, '/home/claude/scripts'); os.chdir('/home/claude'); import s155_slope_lib as Q
MODE = sys.argv[1]; BENCH = {'ch', 'sh'}; PL = ('2nd', '3rd', '4th', '5th', '6th on', 'last but one')
class Chain:
    """pools of interior vords by what stands before them; a draw never uses the line's own page"""
    def __init__(s, lines):
        s.lines = lines; s.P = [collections.defaultdict(list) for _ in range(5)]
        for pg, ws in lines:
            for i in range(1, len(ws) - 1):
                for k in range(5):
                    key = s.key(k, ws, i)
                    if key is not None: s.P[k][key].append((pg, ws[i]))
        s.P = [{k: (np.array([a for a, _ in v], dtype=object), [b for _, b in v]) for k, v in p.items()} for p in s.P]; s.memo = {}
    @staticmethod
    def key(k, ws, i):
        w = ws[i - 1]
        if k == 0: return 0
        if k == 1: return w[-1]
        if k == 2: return (w[0], w[-1])
        if k == 3: return tuple(w)
        return (w[0], w[-1], ws[i - 2][0], ws[i - 2][-1]) if i > 1 else None
    BACK = {0: (0,), 1: (1, 0), 2: (2, 1, 0), 3: (3, 2, 1, 0), 4: (4, 2, 1, 0)}
    def pool(s, kind, ws, i, pg):
        for k in s.BACK[kind]:
            key = s.key(k, ws, i)
            if key is None: continue
            m = s.memo.get((k, key, pg))
            if m is None:
                a = s.P[k].get(key); m = [] if a is None else [w for p, w in zip(*a) if p != pg]; s.memo[(k, key, pg)] = m
            if len(m) >= 5: return m
        return m
    def write(s, kind, rg):
        out = []
        for pg, ws in s.lines:
            n = len(ws); v = [ws[0]]
            for i in range(1, n - 1): c = s.pool(kind, v, i, pg); v.append(c[int(rg.integers(len(c)))])
            out.append((pg, v + ([ws[-1]] if n > 1 else [])))
        return out
def slope(lines, seed, nsh=200): return Q.slope(Q.encode([ws for _, ws in lines], lambda w: w[0]), nsh=nsh, seed=seed)['effect']
def profile(lines, test):
    c = np.zeros((6, 2))
    for _, ws in lines:
        n = len(ws)
        if n < 5: continue
        for i in range(1, n - 1): k = 5 if i == n - 2 else min(i - 1, 4); c[k, 0] += test(ws[i][0]); c[k, 1] += 1
    return c[:, 0] / np.maximum(c[:, 1], 1)
def run(lines, seed, reps, kinds=(0, 1, 2, 3, 4), lead=lambda g: g in BENCH, trail=lambda g: g == 'd', show=True):
    ch = Chain(lines); real = slope(lines, seed, 1000); rg = np.random.default_rng(seed); O = dict(real=real, lead=profile(lines, lead).tolist(), trail=profile(lines, trail).tolist()); nm = '0ABCD'
    for k in kinds:
        R, L, T = [], [], []
        for r in range(reps): t = ch.write(k, rg); R.append(slope(t, seed + r + 1)); L.append(profile(t, lead)); T.append(profile(t, trail))
        O[nm[k]] = dict(mean=float(np.mean(R)), sd=float(np.std(R)), lo=float(np.quantile(R, .025)), hi=float(np.quantile(R, .975)), S=float(np.mean(R)) / real, lead=np.mean(L, 0).tolist(), lead_sd=np.std(L, 0).tolist(), trail=np.mean(T, 0).tolist(), trail_sd=np.std(T, 0).tolist(), fall=[float(np.mean([a[0] - a[3] for a in L])), float(np.std([a[0] - a[3] for a in L]))])
    if show: print(f'   real slope {real:+.4f} | ' + ' | '.join(f'{nm[k]} {O[nm[k]]["mean"]:+.4f} (SD {O[nm[k]]["sd"]:.4f}) S {O[nm[k]]["S"]:.2f}' for k in kinds), flush=True)
    return O
# ------------------------------------------------------------------ known answers
def joined(seed, eps, nF=10, nL=6, pages=86):
    """a text written by one rule and a restart: first glyph depends only on the last glyph before it; the last glyph depends on the vord's own first glyph; every line opens from one fixed state.  eps sets how slowly the start wears off."""
    rg = np.random.default_rng(seed); LP = np.zeros((nF, nL)); FP = np.zeros((nL, nF)); base = rg.dirichlet(np.ones(nF) * 3)
    for f in range(nF): LP[f] = eps * np.eye(nL)[f % nL] + (1 - eps) * rg.dirichlet(np.ones(nL) * 3)
    for l in range(nL): pick = np.zeros(nF); pick[[f for f in range(nF) if f % nL == l]] = 1; FP[l] = eps * pick / pick.sum() + (1 - eps) * base
    out = []
    for p in range(pages):
        for _ in range(13):
            n = int(np.clip(rg.poisson(6) + 1, 2, 14)); l = 0; v = [['F0', 'x', 'L0']]
            for i in range(1, n): f = rg.choice(nF, p=FP[l]); l = rg.choice(nL, p=LP[f]); v.append([f'F{f}', 'x' + str(rg.integers(30)), f'L{l}'])
            out.append((p, v))
    return out
def built(pk):
    import re; U = re.compile(r'c[ktpf]h|ch|sh|[a-z]').findall; b = pickle.load(open(pk, 'rb'))['BUILT']; return [(i, [U(w) for w in l['vords'] if U(w)]) for i, p in enumerate(b) for l in p['lines'] if any(U(w) for w in l['vords'])]
if __name__ == '__main__':
    if MODE in ('dev', 'heldout'):
        d = MODE == 'dev'; OUT = {}
        for e, sd in (((.85, 1), (.93, 2)) if d else ((.8, 11), (.9, 12), (.95, 13))): print(f'one rule and a restart, no place rule (hold {e}, seed {sd}):'); t = joined(sd, e); OUT[f'joined {e} {sd}'] = run(t, 100 + sd, 40, lead=lambda g: g in ('F0', 'F6'), trail=lambda g: g == 'F3')
        for f in ((0, 1) if d else (2, 3, 4)):
            for tag in ('n4lean', 'n4lean4'): print(f'place rule dealt in ({tag}, draw {f}):'); OUT[f'{tag} {f}'] = run(built(f'work/T25_build_{tag}_{f}.pkl'), 200 + f, 40)
        json.dump(OUT, open(f'work/T30_{MODE}.json', 'w'))
