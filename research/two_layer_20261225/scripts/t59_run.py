"""T59: the T58 two-leaf design (frozen) fed with a list that has the herbals' structural words in it. mode dev = half B only, code check; mode held = everything."""
import sys, random, pickle, re, collections, numpy as np, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, '/home/claude/fresh_20261223/scripts')
from t58_split import *
from t59_herbal_list import load, stream, STRUCT, W2S
from t52_zl3b import F as ZL
from t55_card import card, build
from t53_auc_real import chunks, auc
MODE = sys.argv[1]; ND = 2 if MODE == 'dev' else 10; rng = random.Random(5959 if MODE == 'held' else 1)
ROWS = ['join', 'line', 'types', 'one-offs', 'length', 'pairing']; lo = np.array([0.5, 0.5, 0.75, 0.75, 0.9, 0.5]); hi = np.array([1.5, 1.5, 1.25, 1.25, 1.1, 1.5])
pages = parse(); Q = {m.group(1): m.group(2) for m in re.finditer(r'^<(f\w+)>\s+<!.*?\$Q=(\w)', open(ZL, encoding='latin-1').read(), flags=re.M)}
by = lambda i, l: sorted([f for f, p in pages.items() if p['I'] == i and p['L'] == l], key=fkey)
A, B = halves_B(); HA = by('H', 'A'); qs = sorted({Q[f] for f in HA})
S = {k: [(f, l) for f, l in layout(pages, v) if l] for k, v in dict(A=A, B=B, X=[f for f in HA if qs.index(Q[f]) % 2 == 0], Y=[f for f in HA if qs.index(Q[f]) % 2], bath=by('B', 'B'), stars=by('S', 'B')).items()}
plain = lambda L: [[l for _, l in ls] for _, ls in L]; words = lambda P: [w for pg in P for l in pg for w in l]
# --- the list, from the herbals only
T, p104 = load(); ENT = [(s, k, e) for s, E in T.items() for k, e in E.items()]; P104 = set(p104)
RULE = {k for k in STRUCT if sum(any(W2S.get(w) == k and t is None for w, t in e) for *_, e in ENT) >= len(ENT) / 2 and all(any(W2S.get(w) == k and t is None for e in E.values() for w, t in e) for E in T.values())}
assert len(RULE) == 15
def order(st, src=None):
    c = collections.Counter(x for s, _, e in ENT if src is None or s in src for x in stream(e, P104, st)); return [k for k, _ in sorted(c.items(), key=lambda x: (-x[1], x[0]))]
PROSE = {'dictionary', 'short', 'silvatico', 'simon'}
LISTS = {'S0': order(set()), 'S1': order(RULE), 'prose': order(RULE, PROSE), 'verse': order(RULE, {'verse'})}
def pour_items(L, ent, st, shuffle=False):
    """entries one after another, each in its own word order, cut into the manuscript's pages"""
    its = [x for *_, e in ent for x in stream(e, P104, st)]; out, j = [], 0
    need = sum(len(l) for _, ls in L for _, l in ls)
    while len(its) < need: its = its + its
    for _, ls in L:
        n = sum(len(l) for _, l in ls); pg = its[j:j + n]; j += n
        if shuffle: pg = rng.sample(pg, n)
        out.append(pg)
    return out
def signs_of(L):
    c = collections.Counter(sg for _, ls in L for _, l in ls for w in l if re.fullmatch(r'[a-wyz]+', w) for sg in [split(w)[1]] if sg); return c
def make(arm, on, frm, ent):
    L = S[on]
    if arm == 'CEIL':
        c = signs_of(S[frm]); ks = sorted(c, key=lambda k: (-c[k], k)); props = [f'#{i}' for i in range(len(ks))]; need = sum(len(l) for _, ls in L for _, l in ls)
        its = rng.choices(props, weights=[c[k] for k in ks], k=need); cont, j = [], 0
        for _, ls in L: n = sum(len(l) for _, l in ls); cont.append(its[j:j + n]); j += n
    else:
        props = LISTS[{'S1x': 'S1'}.get(arm, arm)]; st = set() if arm == 'S0' else RULE; e = [x for x in ent if arm not in ('prose', 'verse') or (x[0] == 'verse') == (arm == 'verse')]
        cont = pour_items(L, e, st, arm == 'S1x')
    l1, l2 = leaves2(S[frm], props, 'K2', 'S11'); P, sd = write2(L, cont, l1, l2, 'K2', 'S11', 3, rng); ok, n = readback(P, sd, l1); return P, sd, (ok, n), ncells(l1, l2), l1
def seq(ws):
    o = []
    for w in ws: o += glyphs(w) + ['_']
    return o
def bgs(ws): s = seq(ws); n = len(s) - 1; return {k: v / n for k, v in collections.Counter(zip(s, s[1:])).items()}
def D(P, R): a, b = bgs(words(P)), bgs(words(R)); return 0.5 * sum(abs(a.get(k, 0) - b.get(k, 0)) for k in set(a) | set(b))
def bgv(ws, top, n=120):
    out = []
    for i in range(0, len(ws) - n + 1, n): s = seq(ws[i:i + n]); c = collections.Counter(zip(s, s[1:])); out.append([c[b] / (len(s) - 1) for b in top])
    return np.array(out)
def head(ws): c = collections.Counter(x for w in ws for x in [split(w)[1]] if x); n = sum(c.values()); v = [k for _, k in c.most_common()]; return sum(v[:3]) / n, sum(v[:10]) / n
def pour(L, W, j):
    P = []
    for _, ls in L:
        pg = []
        for _, l in ls: pg.append(W[j:j + len(l)]); j += len(l)
        P.append(pg)
    return P
def gate(X, nrep=30):
    g, n = [], len(X)
    for _ in range(nrep): ix = list(range(n)); rng.shuffle(ix); g.append(auc(X[ix[:n // 2]], X[ix[n // 2:]]))
    return float(np.mean(g)), float(np.std(g, ddof=1))
SEC = {'B herbal': [('A', 'B'), ('B', 'A')], 'herbal A': [('X', 'Y'), ('Y', 'X')], 'bathing (leaves from stars)': [('bath', 'stars')], 'stars (leaves from bathing)': [('stars', 'bath')]}
if MODE == 'dev': SEC = {'half B only': [('B', 'A')]}
ARMS = ['S0', 'S1', 'CEIL', 'S1x', 'prose', 'verse'] if MODE == 'held' else ['S0', 'S1']
NS = {p: [w for h in ('ab', 'ba') for i in range(5) for pg in build(f'{p}{h}_{i}')[1] for l in pg for w in l] for p in 'nc'}
print('list sizes', {k: len(v) for k, v in LISTS.items()}, '| first ten of S1', LISTS['S1'][:10]); R = {}
for sec, parts in SEC.items():
    real = {on: plain(S[on]) for on, _ in parts}; allf = sorted([(f, on, i) for on, _ in parts for i, (f, _) in enumerate(S[on])], key=lambda x: fkey(x[0])); join = lambda W: words([W[on][i] for f, on, i in allf]); rw = join(real)
    X = chunks(rw); gm, gs = gate(X); top = [b for b, _ in collections.Counter(zip(*(lambda s: (s, s[1:]))(seq(rw)))).most_common(60)]; X2 = bgv(rw, top); g2, s2 = gate(X2)
    fl = float(np.mean([D(plain(S[frm]), plain(S[on])) for on, frm in parts])); shp = [float(np.mean([D([[rng.choices(words([pg]), k=len(words([pg])))] for pg in real[on]], real[on]) for on, _ in parts])) for _ in range(5)]
    h3, h10 = head(rw); R[sec] = dict(gate=(gm, gs), gate2=(g2, s2), floor=fl, shuffled=shp, head=(h3, h10)); rc = {on: card(real[on]) for on in real}
    print(f"\n== {sec}: {len(allf)} pages, {len(rw)} vords, {len(X)} chunks | classifier bar {gm+2*gs:.3f} (gate {gm:.3f}, SD {gs:.3f}) | two-glyph bar {g2+2*s2:.3f} (gate {g2:.3f}, SD {s2:.3f}) | D floor {fl:.3f}, own vords redrawn {np.mean(shp):.3f} | head {h3:.1%} / {h10:.1%}", flush=True)
    def score(nm, Ws, extra=''):
        ca = {on: np.array([card(W[on]) / rc[on] for W in Ws]) for on in real}; m = {o: v.mean(0) for o, v in ca.items()}; ok = np.all([(v >= lo) & (v <= hi) for v in m.values()], 0)
        a1 = [auc(X, chunks(join(W))) for W in Ws]; a2 = [auc(X2, bgv(join(W), top)) for W in Ws]; d = [float(np.mean([D(W[on], real[on]) for on in real])) for W in Ws]; hd = np.mean([head(join(W)) for W in Ws], 0); sd = lambda v: float(np.std(v, ddof=1)) if len(v) > 1 else float('nan')
        R[sec][nm] = dict(card=m, held=ok.tolist(), auc=a1, auc2=a2, D=d, head=hd.tolist())
        print(f"{nm:18s} rows {int(ok.sum())} out {[r for r, x in zip(ROWS, ok) if not x]} | classifier {np.mean(a1):.3f} ({sd(a1):.3f}) | two-glyph {np.mean(a2):.3f} ({sd(a2):.3f}) | D {np.mean(d):.4f} ({sd(d):.4f}) | head {hd[0]:.1%} / {hd[1]:.1%} | " + ' | '.join(f"{o} {v.round(2).tolist()}" for o, v in m.items()) + extra, flush=True)
    draws = [rng.sample(ENT, len(ENT)) for _ in range(ND)]
    for arm in ARMS:
        Ws, rb, cz, st = [], [0, 0], 0, []
        for e in draws:
            W = {}
            for j, (on, frm) in enumerate(parts):
                k = len(e) // 2 if j else 0; P, sdd, (o, n), cz, l1 = make(arm, on, frm, e[k:] + e[:k]); W[on] = P; rb[0] += o; rb[1] += n; st.append(np.mean([x.startswith('+') for pg in sdd for l in pg for x in l]))
            Ws.append(W)
        R[sec].setdefault('sample', {})[arm] = Ws[0]; score(arm, Ws, f" | read-back {rb[0]}/{rb[1]} | cells {cz} | structural {np.mean(st):.0%}"); R[sec][arm].update(readback=rb, cells=cz, structural=float(np.mean(st)))
    for p, nm in (('n', 'Naibbe Nat. Hist.'), ('c', 'Naibbe Caesar')):
        sz = len(rw); k = max(1, min(5, len(NS[p]) // sz)); Ws = []
        for i in range(k):
            W, j = {}, i * sz
            for on, _ in parts: W[on] = pour(S[on], NS[p], j); j += len(words(real[on]))
            Ws.append(W)
        score(nm, Ws, f' | {k} texts')
pickle.dump(R, open(f'/home/claude/fresh_20261223/work/t59_{MODE}.pkl', 'wb'))
