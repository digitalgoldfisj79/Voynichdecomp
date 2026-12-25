import sys, random, pickle, re, numpy as np, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, '/home/claude/fresh_20261223/scripts')
from t57_two_leaves import *
from t52_zl3b import F as ZL
from t55_card import card, build, mi
from t53_auc_real import chunks, auc
ROWS = ['join', 'line', 'types', 'one-offs', 'length', 'pairing']; KIND, DBL = 'P36', 3
lo = np.array([0.5, 0.5, 0.75, 0.75, 0.9, 0.5]); hi = np.array([1.5, 1.5, 1.25, 1.25, 1.1, 1.5])
pages = parse(); txt = open(ZL, encoding='latin-1').read(); Q = {m.group(1): m.group(2) for m in re.finditer(r'^<(f\w+)>\s+<!.*?\$Q=(\w)', txt, flags=re.M)}
A, B = halves_B(); HA = sorted([f for f, p in pages.items() if p['I'] == 'H' and p['L'] == 'A'], key=fkey); qs = sorted({Q[f] for f in HA}); X = [f for f in HA if qs.index(Q[f]) % 2 == 0]; Y = [f for f in HA if qs.index(Q[f]) % 2 == 1]
print('herbal A quires', qs, 'pages', len(X), len(Y))
lay = {k: [(f, l) for f, l in layout(pages, v) if l] for k, v in dict(A=A, B=B, X=X, Y=Y).items()}
plain = lambda L: [[l for _, l in ls] for _, ls in L]
def pagelink(P, rng):
    out = []
    for g in (lambda w: ''.join(glyphs(w)[:2]), lambda w: ''.join(glyphs(w)[-2:])):
        a = [(g(w), i) for i, pg in enumerate(P) for l in pg for w in l]; x = [u for u, _ in a]; r = mi(a); s = []
        for _ in range(20): y = x[:]; rng.shuffle(y); s.append(mi(list(zip(y, [i for _, i in a]))))
        out.append(r - np.mean(s))
    return out
jab = [said_pages(f'T41__build_jab_{i}.said.txt') for i in range(5)]; jba = [said_pages(f'T41__build_jba_{i}.said.txt') for i in range(5)]
t18 = [said_pages('T18_build.said.txt')] * 5; pB = props_of(jab + jba); pA = props_of(t18[:1]); print('properties: language B list', len(pB), ', herbal A list', len(pA))
rng = random.Random(9090); pr = random.Random(9191); R = {}
def nstream(pre): return [w for h in ('ab', 'ba') for i in range(5) for pg in build(f'{pre}{h}_{i}')[1] for l in pg for w in l]
NS = {p: nstream(p) for p in ('n', 'c')}
def pour(L, words, start):
    P, j = [], start
    for _, ls in L:
        pg = []
        for _, l in ls: pg.append(words[j:j + len(l)]); j += len(l)
        P.append(pg)
    return P
def show(name, res):
    m = {k: np.mean(v, 0) for k, v in res.items()}; sd = {k: np.std(v, 0, ddof=1) for k, v in res.items()}; ks = list(m); ok = np.all([(m[k] >= lo) & (m[k] <= hi) for k in ks], 0)
    print(f"{name:44s} " + ' | '.join(f"{k}: {m[k].round(2).tolist()} SD {sd[k].round(2).tolist()}" for k in ks) + f" | HELD {int(ok.sum())} {[r for r, x in zip(ROWS, ok) if x]}", flush=True); return dict(mean=m, sd=sd, held=ok.tolist())
for sec, (h1, h2), cont, props in (('LANGUAGE B HERBAL', ('A', 'B'), {'A': jba, 'B': jab}, pB), ('HERBAL A', ('X', 'Y'), {'X': t18, 'Y': t18}, pA)):
    ref = {h: card(plain(lay[h])) for h in (h1, h2)}; print('\n==', sec, {h: dict(zip(ROWS, ref[h].round(3).tolist())) for h in ref})
    o = {h1: ref[h2] / ref[h1], h2: ref[h1] / ref[h2]}; ok = np.all([(v >= lo) & (v <= hi) for v in o.values()], 0); print('real other half', {k: v.round(2).tolist() for k, v in o.items()}, 'held', int(ok.sum()))
    out = {k: {f'on {h1}': [], f'on {h2}': []} for k in ('TWO LEAVES (frozen)', 'control: items shuffled, no content order', 'control: one row of fronts for all places')}; full = []; rb = [0, 0]; co = None
    for d in range(5):
        whole = {}
        for on, frm in ((h1, h2), (h2, h1)):
            l1, l2 = leaves(lay[frm], props, KIND); co = cost(l1, l2); C = content_for(lay[on], cont[on][d])
            P, sd = write(lay[on], C, l1, l2, KIND, DBL, rng); a, b = readback(P, sd, l1); rb[0] += a; rb[1] += b; out['TWO LEAVES (frozen)'][f'on {on}'].append(card(P) / ref[on]); whole.update({f: pg for (f, _), pg in zip(lay[on], P)})
            fl = [x for c in C for x in c]; rng.shuffle(fl); k = 0; C2 = []
            for c in C: C2.append(fl[k:k + len(c)]); k += len(c)
            out['control: items shuffled, no content order'][f'on {on}'].append(card(write(lay[on], C2, l1, l2, KIND, DBL, rng)[0]) / ref[on])
            pooled = [(f, [(False, l) for _, l in ls]) for f, ls in lay[frm]]; cnt = collections.Counter(split(w)[0] for _, ls in pooled for _, l in ls for w in l if split(w)[1] and re.fullmatch(r'[a-wyz]+', w)); n = sum(cnt.values()); left = {f: c / n for f, c in cnt.items()}; row = {}
            for c, p in cells(KIND): f = max(sorted(left), key=lambda f: left[f]); row[c] = f; left[f] -= p
            out['control: one row of fronts for all places'][f'on {on}'].append(card(write(lay[on], C, l1, {r: row for r in l2}, KIND, DBL, rng)[0]) / ref[on])
        full.append([whole[f] for f in sorted(whole, key=fkey)])
    R[sec] = {k: show(k, v) for k, v in out.items()}; print('   read-back', rb, '| cost', co)
    nb = {}
    for p, nm in (('n', 'Naibbe, Natural History'), ('c', 'Naibbe, Caesar')):
        res = {}
        for h in (h1, h2):
            sz = sum(len(l) for pg in plain(lay[h]) for l in pg); k = min(5, len(NS[p]) // sz); res[f'on {h}'] = [card(pour(lay[h], NS[p], i * sz)) / ref[h] for i in range(k)]
        R[sec][nm] = show(nm + f' ({k} draws)', res)
        allL = sorted(lay[h1] + lay[h2], key=lambda x: fkey(x[0])); sz = sum(len(l) for pg in plain(allL) for l in pg); nb[nm] = [pour(allL, NS[p], i * sz) for i in range(max(1, len(NS[p]) // sz))]
    allL = sorted(lay[h1] + lay[h2], key=lambda x: fkey(x[0])); real = plain(allL); Xr = chunks([w for pg in real for l in pg for w in l]); g = []
    for _ in range(30): idx = list(range(len(Xr))); rng.shuffle(idx); g.append(auc(Xr[idx[:len(idx) // 2]], Xr[idx[len(idx) // 2:]]))
    print(f'   classifier: real chunks {len(Xr)} gate {np.mean(g):.3f} (SD {np.std(g, ddof=1):.3f})'); print('   page link, first two / last two glyphs, bits: manuscript', np.round(pagelink(real, pr), 3).tolist())
    cl = {'TWO LEAVES (frozen)': full, **nb}
    for nm, Ps in cl.items():
        a = [auc(Xr, chunks([w for pg in P for l in pg for w in l])) for P in Ps]; pl = np.mean([pagelink(P, pr) for P in Ps], 0); R[sec].setdefault('auc', {})[nm] = a; R[sec].setdefault('pagelink', {})[nm] = pl.tolist()
        print(f"   {nm}: AUC {np.mean(a):.3f} (SD {np.std(a, ddof=1) if len(a) > 1 else float('nan'):.3f}, {len(a)} texts) | page link {pl.round(3).tolist()}", flush=True)
    R[sec]['ref'] = ref; R[sec]['cost'] = co; R[sec]['readback'] = rb; R[sec]['sample'] = full[0]; R[sec]['gate'] = (float(np.mean(g)), float(np.std(g, ddof=1)))
pickle.dump(R, open('/home/claude/fresh_20261223/work/t57_held.pkl', 'wb'))
