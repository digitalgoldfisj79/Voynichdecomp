import sys, random, pickle, re, numpy as np, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, '/home/claude/fresh_20261223/scripts')
from t58_split import *
from t52_zl3b import F as ZL
from t55_card import card, build
from t53_auc_real import chunks, auc
ROWS = ['join', 'line', 'types', 'one-offs', 'length', 'pairing']; FE = ['length', 'lenSD', 'pairing', 'types', 'once', 'H1', 'H2', 'maxchar']
lo = np.array([0.5, 0.5, 0.75, 0.75, 0.9, 0.5]); hi = np.array([1.5, 1.5, 1.25, 1.25, 1.1, 1.5])
pages = parse(); Q = {m.group(1): m.group(2) for m in re.finditer(r'^<(f\w+)>\s+<!.*?\$Q=(\w)', open(ZL, encoding='latin-1').read(), flags=re.M)}
by = lambda i, l: sorted([f for f, p in pages.items() if p['I'] == i and p['L'] == l], key=fkey)
A, B = halves_B(); HA = by('H', 'A'); qs = sorted({Q[f] for f in HA})
S = {k: [(f, l) for f, l in layout(pages, v) if l] for k, v in dict(A=A, B=B, X=[f for f in HA if qs.index(Q[f]) % 2 == 0], Y=[f for f in HA if qs.index(Q[f]) % 2], bath=by('B', 'B'), stars=by('S', 'B')).items()}
plain = lambda L: [[l for _, l in ls] for _, ls in L]; words = lambda P: [w for pg in P for l in pg for w in l]
jab = [said_pages(f'T41__build_jab_{i}.said.txt') for i in range(5)]; jba = [said_pages(f'T41__build_jba_{i}.said.txt') for i in range(5)]; t18 = [said_pages('T18_build.said.txt')] * 5
pB, pA = props_of(jab + jba), props_of(t18[:1]); both = [a + b for a, b in zip(jab, jba)]
NS = {p: [w for h in ('ab', 'ba') for i in range(5) for pg in build(f'{p}{h}_{i}')[1] for l in pg for w in l] for p in 'nc'}
def pour(L, W, j):
    P = []
    for _, ls in L:
        pg = []
        for _, l in ls: pg.append(W[j:j + len(l)]); j += len(l)
        P.append(pg)
    return P
SEC = {'B herbal': [('A', 'B', jba, pB), ('B', 'A', jab, pB)], 'herbal A': [('X', 'Y', t18, pA), ('Y', 'X', t18, pA)], 'bathing (untouched)': [('bath', 'stars', both, pB)], 'stars (untouched)': [('stars', 'bath', both, pB)]}
DES = {'SPLIT (K2, S11)': ('K2', 'S11'), 'T57 design (K1, P36)': ('K1', 'P36')}; rng = random.Random(9393); R = {}
for sec, parts in SEC.items():
    allL = sorted([x for on, *_ in parts for x in S[on]], key=lambda x: fkey(x[0])); real = plain(allL); X = chunks(words(real)); n = len(X); g = []; R[sec] = {}
    for _ in range(30): ix = list(range(n)); rng.shuffle(ix); g.append(auc(X[ix[:n // 2]], X[ix[n // 2:]]))
    gm, gs = float(np.mean(g)), float(np.std(g, ddof=1)); sh = [auc(X, chunks([w for pg in real for w in rng.sample(words([pg]), len(words([pg])))])) for _ in range(5)]
    print(f"\n== {sec}: {len(allL)} pages, {len(words(real))} vords, {n} chunks | gate {gm:.3f} (SD {gs:.3f}), bar {gm + 2 * gs:.3f} | manuscript shuffled inside its own pages {np.mean(sh):.3f} ({np.std(sh, ddof=1):.3f})"); R[sec]['gate'] = (gm, gs); R[sec]['inpage'] = sh
    for nm, (k, gr) in DES.items():
        res, au, rb, cz, Y = {}, [], [0, 0], None, []
        for d in range(5):
            W = {}
            for on, frm, cont, props in parts:
                l1, l2 = leaves2(S[frm], props, k, gr); cz = ncells(l1, l2); P, sd = write2(S[on], content_for(S[on], cont[d]), l1, l2, k, gr, 3, rng); a, b = readback(P, sd, l1); rb[0] += a; rb[1] += b
                res.setdefault(on, []).append(card(P) / card(plain(S[on]))); W.update({f: pg for (f, _), pg in zip(S[on], P)})
            T = [W[f] for f in sorted(W, key=fkey)]; y = chunks(words(T)); Y.append(y); au.append(auc(X, y)); R[sec].setdefault('sample', {})[nm] = T if d == 0 else R[sec]['sample'][nm]
        m = {o: np.mean(v, 0) for o, v in res.items()}; s = {o: np.std(v, 0, ddof=1) for o, v in res.items()}; ok = np.all([(v >= lo) & (v <= hi) for v in m.values()], 0)
        al = {FE[i]: round(float(np.mean([auc(X[:, [i]], y[:, [i]]) for y in Y])), 2) for i in range(8)}
        R[sec][nm] = dict(mean=m, sd=s, held=ok.tolist(), auc=au, cells=cz, readback=rb, alone=al, means=np.mean([y.mean(0) for y in Y], 0).tolist())
        print(f"{nm}: " + ' | '.join(f"{o} {m[o].round(2).tolist()} SD {s[o].round(2).tolist()}" for o in m) + f" | rows {int(ok.sum())} out {[r for r, x in zip(ROWS, ok) if not x]} | read-back {rb} | cells {cz} | AUC {np.mean(au):.3f} ({np.std(au, ddof=1):.3f}) | alone {al}", flush=True)
    for p, nm in (('n', 'Naibbe Nat. Hist.'), ('c', 'Naibbe Caesar')):
        res = {}; sz = len(words(real)); kk = max(1, len(NS[p]) // sz); au = [auc(X, chunks(words(pour(allL, NS[p], i * sz)))) for i in range(kk)]
        for on, *_ in parts: z = len(words(plain(S[on]))); res[on] = np.mean([card(pour(S[on], NS[p], i * z)) / card(plain(S[on])) for i in range(max(1, min(5, len(NS[p]) // z)))], 0)
        ok = np.all([(v >= lo) & (v <= hi) for v in res.values()], 0); R[sec][nm] = dict(mean=res, held=ok.tolist(), auc=au); print(f"{nm}: " + ' | '.join(f"{o} {v.round(2).tolist()}" for o, v in res.items()) + f" | rows {int(ok.sum())} | AUC {np.mean(au):.3f} ({len(au)} texts)", flush=True)
pickle.dump(R, open('/home/claude/fresh_20261223/work/t58_held.pkl', 'wb'))
