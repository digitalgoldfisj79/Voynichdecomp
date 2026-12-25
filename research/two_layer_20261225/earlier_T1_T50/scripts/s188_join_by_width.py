"""T31b (3): is the join weaker where the space between two vords is wider?  Plain spaces inside herbal A lines, widths from the Voynich Stats space atlas (character widths), freed of what the two glyphs do to them.
Usage: python3 s188_join_by_width.py"""
import sys; sys.argv = ['x', 'none']; exec(compile(open('/home/claude/scripts/s187_join_bounds.py').read().rsplit("if __name__ ==", 1)[0], 's187', 'exec'), globals())
MK = pickle.load(open('work/s76_mymarks.pkl', 'rb')); R = pickle.load(open('work/s76_breaks.pkl', 'rb'))['rows']; nl = collections.Counter((r['f'], r['ln']) for r in R); U = UNIT.findall
X = [r for r in R if r['f'] in OK and 'P' in r['u'] and r['kind'] == 0 and MK.get((r['f'], r['ln'], r['i'])) == 1 and 0 < r['i'] < nl[(r['f'], r['ln'])] - 1 and re.fullmatch('[a-z]+', r['L']) and re.fullmatch('[a-z]+', r['R'])]
l = [U(r['L'])[-1] for r in X]; f = [U(r['R'])[0] for r in X]; w = np.clip(np.array([r['w'] for r in X]), 0, 3); pg = [r['f'] for r in X]
def resid(w, *cats):
    """width minus the additive effects of the categories (least squares)"""
    M = [np.ones(len(w))]
    for c in cats: M += [np.array([x == v for x in c], float) for v in sorted(set(c))[1:]]
    M = np.array(M).T; return w - M @ np.linalg.lstsq(M, w, rcond=None)[0]
rg = np.random.default_rng(3188); T = J2(list(zip(pg, l, f)), OK); OUT = {}; e = resid(w, l, f, pg); q = np.quantile(e, [1 / 3, 2 / 3]); band = np.digitize(e, q)
print(f'plain spaces used {len(X)} on {len(set(pg))} pages; median width {np.median(w):.2f} characters; join overall {bits(T.keep(list(zip(pg, l, f)))):+.3f}')
def bands(band, k, nm, show=True):
    P = [list(zip(*[np.array(a, dtype=object)[band == b] for a in (pg, l, f)])) for b in range(k)]; V = [T.keep(p) for p in P]; x = [bits(v) for v in V]; pages = sorted(OK); B = []
    S = [np.array([v.get(p, (0, 0)) for p in pages]) for v in V]
    for _ in range(2000): ix = rg.integers(0, len(pages), len(pages)); B.append([s[ix, 0].sum() / max(s[ix, 1].sum(), 1) for s in S])
    B = np.array(B); d = x[0] - x[-1]; se = (B[:, 0] - B[:, -1]).std(); OUT[nm] = dict(join=[float(a) for a in x], se=[float(a) for a in B.std(0)], n=[len(p) for p in P], width=[float(np.median(w[band == b])) for b in range(k)], diff=float(d), diff_se=float(se))
    if show: print(f'   {nm}: ' + ' | '.join(f'width {np.median(w[band == b]):.2f}: {x[b]:+.3f} (SE {B[:, b].std():.3f}, {len(P[b])})' for b in range(k)) + f' | narrowest minus widest {d:+.3f} (SE {se:.3f}); widest keeps {x[-1] / x[0]:.0%}')
bands(band, 3, 'thirds of the freed width'); bands(np.digitize(e, np.quantile(e, [.2, .4, .6, .8])), 5, 'fifths'); bands(np.digitize(w, np.quantile(w, [1 / 3, 2 / 3])), 3, 'thirds of the raw width (glyph shapes left in)')
# planted: a join that fades with the width must be seen.  In the widest third a share h of the followers is swapped for another follower of the same page and band
for h in (0, .25, .5, 1):
    D = []
    for _ in range(100):
        g = np.array(f, dtype=object); wide = np.where(band == 2)[0]; by = collections.defaultdict(list); [by[pg[i]].append(i) for i in wide if rg.random() < h]
        for v in by.values(): v = np.array(v); g[v] = g[rg.permutation(v)]
        P = [list(zip(*[np.array(a, dtype=object)[band == b] for a in (pg, l, list(g))])) for b in (0, 2)]; x = [bits(T.keep(p)) for p in P]; D.append(x[0] - x[1])
    print(f'   planted: join broken at {h:.0%} of the widest third -> narrowest minus widest {np.mean(D):+.3f} (SD {np.std(D):.3f})'); OUT[f'planted {h}'] = [float(np.mean(D)), float(np.std(D))]
json.dump(OUT, open('work/T31b_width.json', 'w'), indent=1)
