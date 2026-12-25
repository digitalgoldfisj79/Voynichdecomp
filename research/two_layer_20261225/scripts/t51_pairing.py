"""T51 instrument: length pairing against a width-fill null. Fresh code, 23 Dec 2026.
usage: python3 t51_pairing.py dev|held|power|real   (each stage writes its own pickle in work/)"""
import sys, pickle, json, numpy as np
sys.path.insert(0, '/home/claude/fresh_20261223/scripts')
from t51_data import load, HB, BATH, herbal_all, SLIM
W = '/home/claude/fresh_20261223/work/'
def lag1(x):
    x = np.asarray(x, float); return float(np.corrcoef(x[:-1], x[1:])[0, 1])
def flat(P): return np.array([x for pg in P for ln in pg for x in ln])
def gids(P): return np.array([i for i, ln in enumerate(l for pg in P for l in pg) for _ in ln])
def caps(P): return [[sum(ln) + len(ln) - 1 for ln in pg] for pg in P]
def fill(stream, cap):
    lines, i, n = [], 0, len(stream)
    for c in cap:
        if i >= n: break
        ln = [stream[i]]; used = stream[i]; i += 1
        while i < n and used + 1 + stream[i] <= c:
            used += 1 + stream[i]; ln.append(stream[i]); i += 1
        lines.append(ln)
    if i < n: lines[-1].extend(stream[i:])
    return lines
def S2(P, rng, k):
    L, G = flat(P), gids(P)
    return float(np.mean([lag1(L[np.lexsort((rng.random(len(L)), G))]) for _ in range(k)]))
def wfill(P, C, rng):
    return [fill([int(v) for v in rng.permutation([x for ln in pg for x in ln])], c) for pg, c in zip(P, C)]
def read(P, C, rng, draws=300, kreal=20):
    s1, s2 = lag1(flat(P)), S2(P, rng, kreal)
    D = []
    for _ in range(draws):
        Q = wfill(P, C, rng); D.append((lag1(flat(Q)), S2(Q, rng, 10)))
    D = np.array(D); m, sd = D.mean(0), D.std(0, ddof=1)
    e1, e2 = s1 - m[0], s2 - m[1]; r1, r2 = e1 / sd[0], e2 / sd[1]
    if e2 < 0.057 or r2 < 2: v = 'ARTEFACT'
    elif e2 >= 0.057 and r2 >= 3 and e1 >= 0.09 and r1 >= 3: v = 'SURVIVES'
    else: v = 'INCONCLUSIVE'
    return dict(S1=s1, S2=s2, null_S1=float(m[0]), null_S2=float(m[1]), sd_S1=float(sd[0]), sd_S2=float(sd[1]),
                ex_S1=float(e1), ex_S2=float(e2), r_S1=float(r1), r_S2=float(r2), verdict=v)
def hist(P):
    L = flat(P); v, c = np.unique(L, return_counts=True); return v, c / c.sum()
def world_iid(P, C, rng, theta, run):
    """lengths from the pooled histogram; two hidden states with mean run length `run`; width-filled in stream order"""
    v, p = hist(P); out = []
    for pg, c in zip(P, C):
        n = sum(len(l) for l in pg); st = rng.integers(2); s = []
        for _ in range(n):
            if rng.random() < 1.0 / run: st = 1 - st
            w = p * np.exp((1 if st else -1) * theta * v); s.append(int(rng.choice(v, p=w / w.sum())))
        out.append(fill(s, c))
    return out
def world_own(P, C, rng, theta, run):
    """the page's own vords, drawn without replacement with the same two-state tilt; width-filled"""
    out = []
    for pg, c in zip(P, C):
        pool = np.array([x for l in pg for x in l]); alive = np.ones(len(pool), bool); st = rng.integers(2); s = []
        for _ in range(len(pool)):
            if rng.random() < 1.0 / run: st = 1 - st
            w = np.where(alive, np.exp((1 if st else -1) * theta * pool), 0.0); j = rng.choice(len(pool), p=w / w.sum())
            alive[j] = False; s.append(int(pool[j]))
        out.append(fill(s, c))
    return out
def stage(name, P, maker, thetas, run, seed, nw=20):
    C = caps(P); rng = np.random.default_rng(seed); R = {}
    for th in thetas:
        rows = [read(maker(P, C, rng, th, run), C, rng) for _ in range(nw)]
        R[th] = rows
        print(f"{name} theta {th}: mean S1 {np.mean([r['S1'] for r in rows]):+.3f}  mean S2 {np.mean([r['S2'] for r in rows]):+.3f}  "
              f"mean ratio S1 {np.mean([r['r_S1'] for r in rows]):+.2f} S2 {np.mean([r['r_S2'] for r in rows]):+.2f}  "
              f"SURVIVES {sum(r['verdict']=='SURVIVES' for r in rows)}/{nw}  ARTEFACT {sum(r['verdict']=='ARTEFACT' for r in rows)}/{nw}", flush=True)
    pickle.dump(R, open(W + f't51_{name}.pkl', 'wb')); return R
if __name__ == '__main__':
    st = sys.argv[1]
    if st == 'dev':   stage('dev', load('ZLZB', HB), world_iid, [0.0, 0.1, 0.2, 0.3, 0.4], 8, 5101)
    if st == 'held':  stage('held', load('ZLZB', BATH), world_iid, [float(x) for x in sys.argv[2:]], 4, 5202)
    if st == 'power': stage('power', load('ZLZB', HB), world_own, [0.0, 0.1, 0.2, 0.3, 0.4, 0.6], 8, 5303)
    if st == 'real':
        rng = np.random.default_rng(5404); R = {}
        d = json.load(open(SLIM))['pages']; HA = [f for f in herbal_all(d) if f not in HB]
        for tag, rd, fol, unit in (('B herbal, ZL, characters', 'ZLZB', HB, 'char'), ('B herbal, Takahashi, characters', 'TTLI', HB, 'char'),
                                   ('B herbal, ZL, glyph units', 'ZLZB', HB, 'glyph'), ('herbal A (88 pages), ZL, characters; descriptive', 'ZLZB', HA, 'char')):
            P = load(rd, fol, unit); R[tag] = read(P, caps(P), rng, 300, 200)
            L, G = flat(P), gids(P)
            pgid = np.array([i for i, pg in enumerate(P) for l in pg for _ in l])
            R[tag]['S_page_shuffle'] = float(np.mean([lag1(L[np.lexsort((rng.random(len(L)), pgid))]) for _ in range(200)]))
            R[tag]['n'] = int(len(L)); print(tag, json.dumps({k: (round(x, 4) if isinstance(x, float) else x) for k, x in R[tag].items()}), flush=True)
        pickle.dump(R, open(W + 't51_real.pkl', 'wb'))
