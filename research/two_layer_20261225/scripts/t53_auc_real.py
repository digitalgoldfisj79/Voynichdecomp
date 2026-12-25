"""T53: the old chunk classifier's real side on ZL3b. Fresh loader; chunks() and auc() copied from the old s370_auc.py."""
import sys, re, pickle, random, numpy as np
sys.path.insert(0, '/home/claude/fresh_20261223/scripts')
from t52_zl3b import parse
from t51_data import HB, fkey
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
        sc = StandardScaler().fit(X[tr]); m = LogisticRegression(max_iter=2000).fit(sc.transform(X[tr]), y[tr]); p[te] = m.predict_proba(sc.transform(X[te]))[:, 1]
    return float(roc_auc_score(y, p))
def text(pages, folios, ptype):
    out = []
    for f in sorted(folios, key=fkey):
        pg = [p for lo in pages[f]['loci'] if (not ptype or lo['type'] == ptype) for seg in lo['segs'] for w in seg for p in w.split(',') if p]
        if pg: out.append(pg)
    return out
if __name__ == '__main__':
    pages = parse(); rnd = random.Random(5808); R = {}
    HDR = [f for f, p in pages.items() if p['I'] == 'H' and p['L'] == 'B']
    FE = ['len', 'lenSD', 'pairing', 'types', 'once', 'H1', 'H2', 'maxchar']
    for tag, P in (('A 27 pages, all loci', text(pages, HB, None)), ('B 27 pages, paragraph loci', text(pages, HB, 'P')), ('C 32 header pages, paragraph loci', text(pages, HDR, 'P'))):
        real = [w for pg in P for w in pg]; X = chunks(real); n = len(X)
        def inpage(): return [w for pg in P for w in rnd.sample(pg, len(pg))]
        def across(): return rnd.sample(real, len(real))
        a_in = [auc(X, chunks(inpage())) for _ in range(5)]; a_ac = [auc(X, chunks(across())) for _ in range(5)]
        a_pair = [auc(X[:, [2]], chunks(inpage())[:, [2]]) for _ in range(5)]
        gate = []
        for _ in range(30):
            idx = list(range(n)); rnd.shuffle(idx); h = n // 2; gate.append(auc(X[idx[:h]], X[idx[h:]]))
        R[tag] = dict(vords=len(real), chunks=n, means=dict(zip(FE, X.mean(0).round(4).tolist())), pairing_se=float(X[:, 2].std(ddof=1) / np.sqrt(n)), pairing_by_chunk=X[:, 2].round(3).tolist(),
                      auc_inpage=(float(np.mean(a_in)), float(np.std(a_in, ddof=1))), auc_across=(float(np.mean(a_ac)), float(np.std(a_ac, ddof=1))), auc_inpage_pairing_only=float(np.mean(a_pair)), gate=(float(np.mean(gate)), float(np.std(gate, ddof=1))))
        r = R[tag]; print(f"{tag}: vords {r['vords']} chunks {n} | {r['means']} | pairing SE {r['pairing_se']:.3f} | in-page anchor {r['auc_inpage'][0]:.3f} ({r['auc_inpage'][1]:.3f}) pairing alone {r['auc_inpage_pairing_only']:.3f} | across {r['auc_across'][0]:.3f} ({r['auc_across'][1]:.3f}) | gate {r['gate'][0]:.3f} ({r['gate'][1]:.3f})", flush=True)
    A = np.array(R['A 27 pages, all loci']['pairing_by_chunk']); print('A pairing by chunk, largest three:', sorted(A.tolist())[-3:], 'index of max', int(A.argmax()))
    pickle.dump(R, open('/home/claude/fresh_20261223/work/t53_auc_real.pkl', 'wb'))
