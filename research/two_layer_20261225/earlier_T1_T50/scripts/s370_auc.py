"""T46: the eight-measure chunk classifier of 11 November 2026 (120-word chunks, logistic regression, 5-fold) on the language B herbal pages:
real against the desk version, V9 and Naibbe, with a real-against-real gate and shuffled anchors.   Usage: python3 -I s370_auc.py CHUNK   (120 or 60)"""
import sys, os, re, json, pickle, random, collections
import numpy as np
os.chdir('/home/claude'); N = int(sys.argv[1]); OUT = f'work/T46/auc_{N}.json'; okw = lambda w: re.fullmatch(r'[a-z]+', w) is not None
# ---- copied unchanged from the 13 November passage (scripts/wider.py via leaf4.py, leaf7.py)
def chunks(toks, n=120):
    from collections import Counter
    out = []
    for i in range(0, len(toks) - n + 1, n):
        t = toks[i:i + n]; s = "".join(t); ln = np.array([len(w) for w in t], float); c = Counter(t); ch = Counter(s); N = len(s)
        p = np.array(list(ch.values())) / N; h1 = -(p * np.log2(p)).sum(); bg = Counter(s[j:j + 2] for j in range(N - 1)); q = np.array(list(bg.values())) / (N - 1); h2 = -(q * np.log2(q)).sum() - h1
        out.append([ln.mean(), ln.std(), np.corrcoef(ln[:-1], ln[1:])[0, 1], len(c) / n, sum(1 for v in c.values() if v == 1) / n, h1, h2, p.max()])
    return np.array(out)
def auc(A, B, seed=0):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import StratifiedKFold
    from sklearn.metrics import roc_auc_score
    X = np.vstack([A, B]); y = np.array([1] * len(A) + [0] * len(B)); p = np.zeros(len(y))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
        # ---- from here to the return: REBUILT, the passage was cut off after the line above
        sc = StandardScaler().fit(X[tr]); m = LogisticRegression(max_iter=2000).fit(sc.transform(X[tr]), y[tr]); p[te] = m.predict_proba(sc.transform(X[te]))[:, 1]
    return float(roc_auc_score(y, p))
FE = ['word length', 'length SD', 'length pairing', 'type share', 'once-only share', 'H1', 'H2', 'largest character share']
# ---- texts
R = pickle.load(open('work/T37/real_herbalB.pkl', 'rb')); ORDER = [p['source'] for p in R['BUILT']]; REF = {n: [p['source'] for p in pickle.load(open(f'work/T37/real_{n}.pkl', 'rb'))['BUILT']] for n in ('herbalB', 'herbalBhA', 'herbalBhB')}
def pages(B, ref=None):
    """page name -> clean vords.  V9 builds name their pages by recipe source, in the order of the layout they were poured into: those are matched by position (ref)."""
    names = [p['source'] for p in B['BUILT']]
    if ref and not set(names) <= set(REF['herbalB']): assert len(names) == len(REF[ref]); names = REF[ref]
    return {n: [w for l in p['lines'] for w in l['vords'] if okw(w)] for n, p in zip(names, B['BUILT'])}
RP = pages(R); real = [w for s in ORDER for w in RP[s]]; H = json.load(open('work/T41/halves.json'))
def built(a, b, i, d='work/T41'):
    P = {}; [P.update(pages(pickle.load(open(f'{d}/build_{t}_{i}.pkl', 'rb')), 'herbalBhB' if t.endswith('ab') else 'herbalBhA')) for t in (a, b)]; assert set(P) == set(ORDER), (a, set(ORDER) ^ set(P)); return [w for s in ORDER for w in P[s]]
T = {'DESK': [built('kab', 'kba', i) for i in range(5)], 'DESK, no looking ahead': [built('jab', 'jba', i) for i in range(5)], 'V9 from halves': [built('hab', 'hba', i) for i in range(5)],
     'V9 built on all 27 pages (not held out)': [[w for s in ORDER for w in pages(pickle.load(open(f'work/T40/build_w9_{i}.pkl', 'rb')), 'herbalB')[s]] for i in range(5)],
     'Naibbe, Natural History': [built('nab', 'nba', i) for i in range(5)], 'Naibbe, Caesar': [built('cab', 'cba', i) for i in range(5)]}
rnd = random.Random(20261223)
def shuf_page():
    out = []
    for s in ORDER: w = RP[s][:]; rnd.shuffle(w); out += w
    return out
def shuf_all(): w = real[:]; rnd.shuffle(w); return w
T['ANCHOR real, words shuffled inside each page'] = [shuf_page() for _ in range(5)]; T['ANCHOR real, words shuffled across the pages'] = [shuf_all() for _ in range(5)]
CR = chunks(real, N); res = dict(chunk=N, real_chunks=len(CR), real_vords=len(real), real_means=dict(zip(FE, CR.mean(0).round(4).tolist())))
# ---- gate: 30 random half-splits of the real chunks
g = []; rg = np.random.RandomState(0)
for _ in range(30): ix = rg.permutation(len(CR)); h = len(CR) // 2; g.append(auc(CR[ix[:h]], CR[ix[h:]]))
res['gate'] = dict(mean=float(np.mean(g)), sd=float(np.std(g, ddof=1)), bar=float(np.mean(g) + 2 * np.std(g, ddof=1)))
A = chunks([w for s in ORDER if s in H['A'] for w in RP[s]], N); Bc = chunks([w for s in ORDER if s in H['B'] for w in RP[s]], N); res['real half A against real half B'] = dict(auc=auc(A, Bc), chunks=(len(A), len(Bc)))
res['texts'] = {}
for name, draws in T.items():
    C = [chunks(d, N) for d in draws]; a0 = [auc(CR, c) for c in C]; a10 = [float(np.mean([auc(CR, c, s) for s in range(10)])) for c in C]; pooled = auc(CR, np.vstack(C))
    res['texts'][name] = dict(auc_by_draw=a0, mean=float(np.mean(a0)), sd=float(np.std(a0, ddof=1)), mean_over_10_splits=float(np.mean(a10)), pooled_five_draws=pooled, told_apart=bool(np.mean(a0) > res['gate']['bar']), vords=len(draws[0]), means=dict(zip(FE, np.vstack(C).mean(0).round(4).tolist())))
    print(f"{name[:46]:46s} AUC {np.mean(a0):.3f} (SD {np.std(a0, ddof=1):.3f}) by draw {[round(x, 2) for x in a0]} | 10 splits {np.mean(a10):.3f} | pooled {pooled:.3f} | {'TOLD APART' if res['texts'][name]['told_apart'] else 'not flagged'}")
print(f"chunks of {N}: real {len(CR)} chunks | gate {res['gate']['mean']:.3f} (SD {res['gate']['sd']:.3f}), told apart above {res['gate']['bar']:.3f} | real half A against half B {res['real half A against real half B']}")
print('means  ' + ' | '.join(FE)); print('real   ' + ' | '.join(f'{v:.3f}' for v in res['real_means'].values()))
for n in ('DESK', 'V9 from halves', 'Naibbe, Natural History'): print(f'{n[:6]:6s} ' + ' | '.join(f'{v:.3f}' for v in res['texts'][n]['means'].values()))
json.dump(res, open(OUT, 'w'), indent=1); pickle.dump(dict(real=CR, texts={k: [chunks(d, N) for d in v] for k, v in T.items()}), open(f'work/T46/chunks_{N}.pkl', 'wb'))
