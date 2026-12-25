import sys, random, pickle, collections, numpy as np, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, '/home/claude/fresh_20261223/scripts')
from t58_split import *
from t55_card import build
from t53_auc_real import chunks, auc
H = pickle.load(open('/home/claude/fresh_20261223/work/t58_held.pkl', 'rb')); d = {s: float(np.mean(H[s]['T57 design (K1, P36)']['auc']) - np.mean(H[s]['SPLIT (K2, S11)']['auc'])) for s in H}; print('exact AUC falls', {k: round(v, 4) for k, v in d.items()})
pages = parse(); rng = random.Random(9494); by = lambda i, l: sorted([f for f, p in pages.items() if p['I'] == i and p['L'] == l], key=fkey)
A, B = halves_B(); S = {k: [(f, l) for f, l in layout(pages, v) if l] for k, v in dict(A=A, B=B, bath=by('B', 'B'), stars=by('S', 'B')).items()}
plain = lambda L: [[l for _, l in ls] for _, ls in L]; words = lambda P: [w for pg in P for l in pg for w in l]
jab = [said_pages(f'T41__build_jab_{i}.said.txt') for i in range(5)]; jba = [said_pages(f'T41__build_jba_{i}.said.txt') for i in range(5)]; pB = props_of(jab + jba); R = {'falls': d}
def make(k, g, fA, fB, i):
    W = {}
    for on, frm, c in (('A', fA, jba), ('B', fB, jab)): l1, l2 = leaves2(S[frm], pB, k, g); P, _ = write2(S[on], content_for(S[on], c[i % 5]), l1, l2, k, g, 3, rng); W.update({f: pg for (f, _), pg in zip(S[on], P)})
    return W
def gate(X, nrep=60):
    g = []; n = len(X)
    for _ in range(nrep): ix = list(range(n)); rng.shuffle(ix); g.append(auc(X[ix[:n // 2]], X[ix[n // 2:]]))
    return float(np.mean(g)), float(np.std(g, ddof=1))
real = {f: pg for k in 'AB' for (f, _), pg in zip(S[k], plain(S[k]))}; ALL = sorted(real, key=fkey); T = lambda W, F: words([W[f] for f in F])
split_ = [make('K2', 'S11', 'B', 'A', i) for i in range(20)]
for nm, F, n in (('all 26 pages', ALL, 120), ('all 26 pages', ALL, 60), ('half A only (untouched by the choice)', A, 120), ('half A only (untouched by the choice)', A, 60), ('half B only', B, 60)):
    X = chunks(T(real, F), n); gm, gs = gate(X); a = [auc(X, chunks(T(W, F), n)) for W in split_]; sh = [auc(X, chunks([w for f in F for w in rng.sample(words([real[f]]), len(words([real[f]])))], n)) for _ in range(10)]
    R[(nm, n)] = dict(auc=a, gate=(gm, gs), shuffle=sh); print(f"b1 {nm}, {n} a chunk ({len(X)} chunks): split {np.mean(a):.3f} (SD {np.std(a, ddof=1):.3f}) | gate {gm:.3f} (SD {gs:.3f}) bar {gm + 2 * gs:.3f} {'OVER' if np.mean(a) > gm + 2 * gs else 'under'} | manuscript shuffled in pages {np.mean(sh):.3f}", flush=True)
for src in ('stars', 'bath'):
    W_ = [make('K2', 'S11', src, src, i) for i in range(20)]
    for n in (120, 60): X = chunks(T(real, ALL), n); a = [auc(X, chunks(T(W, ALL), n)) for W in W_]; R[('leaves ' + src, n)] = a; print(f"b2 leaves from {src}, {n} a chunk: {np.mean(a):.3f} (SD {np.std(a, ddof=1):.3f}) | bar {sum(R[('all 26 pages', n)]['gate'][i] * (1, 2)[i] for i in (0, 1)):.3f}", flush=True)
def seq(ws):
    o = []
    for w in ws: o += glyphs(w) + ['_']
    return o
top = [b for b, _ in collections.Counter(zip(*(lambda s: (s, s[1:]))(seq(T(real, ALL))))).most_common(60)]
def bg(ws, n=120):
    out = []
    for i in range(0, len(ws) - n + 1, n): s = seq(ws[i:i + n]); c = collections.Counter(zip(s, s[1:])); out.append([c[b] / (len(s) - 1) for b in top])
    return np.array(out)
old = [make('K1', 'P36', 'B', 'A', i) for i in range(10)]; X = bg(T(real, ALL)); gm, gs = gate(X); R['b3'] = {'gate': (gm, gs)}; print(f"b3 two-glyph sequences: gate {gm:.3f} (SD {gs:.3f}) bar {gm + 2 * gs:.3f}")
nai = {p: [{f: pg for h in ('ab', 'ba') for f, pg in zip(build(f'k{h}_0')[0], build(f'{p}{h}_{i}')[1])} for i in range(5)] for p in 'nc'}
shuf = [{f: [rng.sample(words([real[f]]), len(words([real[f]])))] for f in ALL} for _ in range(10)]
for nm, Ws in (('split', split_), ('T57 design', old), ('Naibbe Nat. Hist.', nai['n']), ('Naibbe Caesar', nai['c']), ('manuscript shuffled in pages', shuf)): a = [auc(X, bg(T(W, ALL))) for W in Ws]; R['b3'][nm] = a; print(f"   {nm}: {np.mean(a):.3f} (SD {np.std(a, ddof=1):.3f})", flush=True)
oth = {p for f, pg in pages.items() if f not in real and f != 'f66r' for lo_ in pg['loci'] for s in lo_['segs'] for w in s for p in w.split(',') if p}; print('vord types outside language B herbal', len(oth)); R['b4'] = {}
for nm, Ws in (('manuscript', [real]), ('split', split_), ('T57 design', old), ('Naibbe Nat. Hist.', nai['n']), ('Naibbe Caesar', nai['c'])):
    v = np.array([(np.mean([w in oth for w in T(W, ALL)]), np.mean([w in oth for w in set(T(W, ALL))])) for W in Ws]); R['b4'][nm] = v; print(f"b4 {nm}: tokens attested elsewhere {v[:, 0].mean():.1%}, types {v[:, 1].mean():.1%}", flush=True)
pickle.dump(R, open('/home/claude/fresh_20261223/work/t58_bounds.pkl', 'wb'))
P = H['B herbal']['sample']['SPLIT (K2, S11)']; print('\n'.join(' '.join(l) for l in P[3][:5]))
