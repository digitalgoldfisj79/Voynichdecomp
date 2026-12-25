"""T70 post hoc: is the vocabulary gap in the fronts or in the signs? Swap one part for the manuscript's own, position by position."""
import sys
SRC69 = open('/home/claude/fresh_20261223/scripts/t69_naibbe_ruler.py').read(); exec(SRC69.split("\nnb = {os.path.basename")[0]); rng = random.Random(7171)
SK = list(SEC); HK = {k: [[p for p in H[h] if secof[p[0]] == k] for h in (0, 1)] for k in SK}
def ours_sec():
    W = {}
    for k in SK:
        for h in (0, 1):
            l1, l2 = leaves2(HK[k][1 - h], PL, 'K2', 'S11'); P, _ = write5(HK[k][h], laps(HK[k][h]), l1, l2, 'none', 'kind', 'same', [0, 0])
            for (f, _), pg in zip(HK[k][h], P): W[f] = pg
    return [W[f] for f, _ in ALLP]
def stats(ws):
    c = collections.Counter(ws); v = sorted(c.values(), reverse=True); n = len(ws); return np.array([len(c), sum(x == 1 for x in v) / len(v), v[0] / n, sum(v[:70]) / n, np.mean([len(set(ws[i:i + 1000])) / 1000 for i in range(0, n - 1000, 50)])])
R = collections.defaultdict(list)
for d in range(5):
    W = ours_sec(); arms = collections.defaultdict(list)
    for pm, pb in zip(MSB, W):
        for lm, lb in zip(pm, pb):
            for m, b in zip(lm, lb):
                if not OK.fullmatch(m): continue
                fm, sm = split(m); fb, sb = split(b); arms['manuscript'].append(m); arms['ours'].append(b)
                arms['our fronts, manuscript signs'].append(fb + sm if sm else b); arms['manuscript fronts, our signs'].append(fm + sb if sm else b)
                arms['manuscript, signs only'].append(sm or m); arms['ours, signs only'].append(sb)
                arms['manuscript, fronts only'].append(fm if sm else m); arms['ours, fronts only'].append(fb)
    for k, ws in arms.items(): R[k].append(stats(ws))
print(f"{'':32s} {'types':>7s} {'once':>6s} {'top vord':>9s} {'top 70':>7s} {'per 1,000':>9s}")
for k, v in R.items(): m = np.mean(v, 0); print(f"{k:32s} {m[0]:7.0f} {m[1]:6.1%} {m[2]:9.2%} {m[3]:7.1%} {m[4]:9.3f}")
