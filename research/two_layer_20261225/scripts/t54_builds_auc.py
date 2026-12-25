"""T54: the old chat's builds through the chunk classifier against ZL3b. Fresh code except chunks()/auc() (via t53)."""
import sys, re, pickle, random, numpy as np, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, '/home/claude/fresh_20261223/scripts')
from t52_zl3b import parse
from t51_data import HB, fkey
from t53_auc_real import chunks, auc, text
BD = '/home/claude/up_BUILD_TEXTS/build_texts/'
def build_pages(tag):
    """{folio: [vords]} from one exported build file"""
    P, cur = {}, None
    for ln in open(BD + f'T41__build_{tag}.txt', encoding='utf-8', errors='replace'):
        m = re.match(r'== page \d+ \| source: (\S+)', ln)
        if m: cur = f'{len(P):03d}|' + m.group(1); P[cur] = []; continue
        if cur is not None: P[cur] += [w for w in ln.split() if re.fullmatch(r'[a-z]+', w)]
    return P
def built(a, b, i, drop=()):
    P = {}
    for t in (a, b):
        Q = build_pages(f'{t}_{i}'); names = [k.split('|')[1] for k in Q]
        if not all(re.fullmatch(r'f\d+[rv]\d*', x) for x in names):   # pages named by recipe source: take the folio names, by position, from the desk build on the same layout
            ref = [k.split('|')[1] for k in build_pages(f"k{t[1:]}_0")]; assert len(ref) == len(names), (t, len(ref), len(names)); names = ref
        P.update(dict(zip(names, Q.values())))
    return [w for f in sorted(P, key=fkey) if f not in drop for w in P[f]], len(P)
if __name__ == '__main__':
    pages = parse(); rnd = random.Random(5909); R = {}
    FR = {'OLD (all loci, 27 pages)': ([w for pg in text(pages, HB, None) for w in pg], ()),
          'PRIMARY (paragraph text, f66r out)': ([w for pg in text(pages, [f for f in HB if f != 'f66r'], 'P') for w in pg], ('f66r',))}
    for fr, (real, drop) in FR.items():
        X = chunks(real); n = len(X); gate = []
        for _ in range(30):
            idx = list(range(n)); rnd.shuffle(idx); gate.append(auc(X[idx[:n // 2]], X[idx[n // 2:]]))
        g, gs = float(np.mean(gate)), float(np.std(gate, ddof=1)); bar = g + 2 * gs
        print(f"{fr}: real vords {len(real)} chunks {n} pairing {X[:,2].mean():.3f} | gate {g:.3f} (SD {gs:.3f}) bar {bar:.3f}", flush=True)
        R[fr] = dict(real_vords=len(real), chunks=n, real_means=X.mean(0).tolist(), gate=g, gate_sd=gs, bar=bar, builds={})
        for name, a, b in (('DESK', 'kab', 'kba'), ('V9 from halves', 'hab', 'hba'), ('Naibbe Nat. Hist.', 'nab', 'nba'), ('Naibbe Caesar', 'cab', 'cba')):
            rows = []
            for i in range(5):
                t, npg = built(a, b, i, drop); Y = chunks(t); no = [0, 1, 3, 4, 5, 6, 7]
                rows.append([auc(X, Y), auc(X[:, no], Y[:, no]), auc(X[:, [2]], Y[:, [2]]), float(Y[:, 2].mean()), float(Y[:, 0].mean()), len(t), npg])
            A = np.array(rows); m, s = A.mean(0), A.std(0, ddof=1)
            R[fr]['builds'][name] = dict(rows=rows, mean=m.tolist(), sd=s.tolist(), told=bool(m[0] > bar))
            print(f"  {name:18s} pages {int(m[6])} vords {int(m[5])} | all eight {m[0]:.3f} ({s[0]:.3f}) {'TOLD APART' if m[0] > bar else 'not told apart'} | without pairing {m[1]:.3f} ({s[1]:.3f}) | pairing alone {m[2]:.3f} ({s[2]:.3f}) | build pairing {m[3]:+.3f} | length {m[4]:.2f}", flush=True)
    pickle.dump(R, open('/home/claude/fresh_20261223/work/t54_builds_auc.pkl', 'wb'))
