"""T31b (3), bounds and replication: is the join weaker across wider ordinary spaces?  Usage: python3 s189_width_bounds.py"""
import sys, csv; sys.argv = ['x', 'none']; exec(compile(open('/home/claude/scripts/s188_join_by_width.py').read().split("rg = np.random.default_rng(3188)")[0], 's188', 'exec'), globals())
rg = np.random.default_rng(3189); OUT = {}
def fit(nm, pg, l, f, w, extra=(), keep=None, k=3):
    pg, l, f = (np.array(a, dtype=object) for a in (pg, l, f)); w = np.asarray(w, float); keep = np.ones(len(w), bool) if keep is None else np.asarray(keep); e = resid(w, *( [list(l), list(f), list(pg)] + [list(x) for x in extra])); T = J2(list(zip(pg, l, f)), set(pg)); pg, l, f, e, w = pg[keep], l[keep], f[keep], e[keep], w[keep]
    band = np.digitize(e, np.quantile(e, [i / k for i in range(1, k)])); pages = sorted(set(pg)); S = []
    for b in range(k): v = T.keep(list(zip(pg[band == b], l[band == b], f[band == b]))); S.append(np.array([v.get(p, (0, 0)) for p in pages]))
    x = [s[:, 0].sum() / s[:, 1].sum() for s in S]; B = np.array([[s[ix, 0].sum() / max(s[ix, 1].sum(), 1) for s in S] for ix in (rg.integers(0, len(pages), len(pages)) for _ in range(2000))]); ref = max(x[:-1]) if False else x[0]; d = x[0] - x[-1]; se = (B[:, 0] - B[:, -1]).std(); near = np.mean(x[:-1]); dn = near - x[-1]; sn = (B[:, :-1].mean(1) - B[:, -1]).std()
    OUT[nm] = dict(n=int(len(e)), width=[float(np.median(w[band == b])) for b in range(k)], join=[float(a) for a in x], se=[float(a) for a in B.std(0)], diff=float(d), diff_se=float(se), near_minus_wide=float(dn), near_se=float(sn), keeps=float(x[-1] / x[0]), keeps_near=float(x[-1] / near)); print(f'{nm:58s} n {len(e):6d} | ' + ' | '.join(f'{np.median(w[band == b]):.2f}: {x[b]:+.3f} ({B[:, b].std():.3f})' for b in range(k)) + f' | widest keeps {x[-1] / x[0]:.0%} of the narrowest ({d / se:.1f} SE), {x[-1] / near:.0%} of the rest ({dn / sn:.1f} SE)', flush=True); return band
L = [U(r['L']) for r in X]; Rr = [U(r['R']) for r in X]; mid = np.array([(r['i'] + 1) / (nl[(r['f'], r['ln'])] + 1) for r in X]); cL = collections.Counter(r['L'] for r in X); cR = collections.Counter(r['R'] for r in X)
print('HERBAL A, hand 1, word boxes: width of the space (characters): join in bits (SE)'); fit('all plain spaces', pg, l, f, w); fit('without a- vords', pg, l, f, w, keep=[a != 'a' for a in f]); fit('without vords of one or two glyphs on either side', pg, l, f, w, keep=[len(a) > 2 and len(b) > 2 for a, b in zip(L, Rr)]); fit('first half of the line', pg, l, f, w, keep=mid < .5); fit('second half of the line', pg, l, f, w, keep=mid >= .5)
fit('widths freed of the vords themselves (seen 8 times or more)', pg, l, f, w, extra=([r['L'] if cL[r['L']] >= 8 else '-' for r in X], [r['R'] if cR[r['R']] >= 8 else '-' for r in X]))
K_ = pickle.load(open('work/T14_key.pkl', 'rb')); PGS = json.load(open('work/T14_pages_scale.json')); usable = {f_ for f_, p in PGS.items() if p['cw'] >= 13 and p.get('gaps')}; Y = []
for r in csv.DictReader(open('work/T14_ink_v2.csv')):
    k = K_[int(r['id'])]
    if k['f'] in usable and r['E4_gap'] != 'nan' and k['mark'] == 1 and 1 < k['i'] < k['n'] and re.fullmatch('[a-z]+', k['L']) and re.fullmatch('[a-z]+', k['R']): Y.append(dict(k, ink=float(r['E4_gap']) / PGS[k['f']]['cw']))
print(f'\nLANGUAGE B, hands 2 and 3, other pages (none of them herbal A): {len(Y)} plain spaces on {len({y["f"] for y in Y})} pages')
yp, yl, yf = [y['f'] for y in Y], [U(y['L'])[-1] for y in Y], [U(y['R'])[0] for y in Y]; box = np.clip([y['box_w'] for y in Y], 0, 3); ink = np.clip([y['ink'] for y in Y], 0, 3); print('correlation of box width and ink width', round(float(np.corrcoef(box, ink)[0, 1]), 2))
for nm, wd in (('word boxes', box), ('ink', ink)):
    fit(f'B, {nm}: all', yp, yl, yf, wd); fit(f'B, {nm}: without a- vords', yp, yl, yf, wd, keep=[a != 'a' for a in yf]); fit(f'B, {nm}: without a- and l- vords', yp, yl, yf, wd, keep=[a not in ('a', 'l') for a in yf]); fit(f'B, {nm}: vords of three glyphs or more', yp, yl, yf, wd, keep=[len(U(y['L'])) > 2 and len(U(y['R'])) > 2 for y in Y])
json.dump(OUT, open('work/T31b_bounds.json', 'w'), indent=1)
