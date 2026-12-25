"""T14 Phase 1: which ink variant tells known answers apart, and does it ignore box placement?  Contacts under test (a or o after -r or -s) are removed first.
Pages: usable = 13 px a letter or more.  Development = the five folia of the 12 December record plus every other remaining page; held out = the rest.
Usage: python3 -I s89_phase1_ink.py dev|heldout OUTJSON"""
import sys, csv, json, pickle, re
import numpy as np
MODE, OUT = sys.argv[1], sys.argv[2]; K = pickle.load(open('work/T14_key.pkl', 'rb')); PG = json.load(open('work/T14_pages_scale.json')); FIVE = ['f79v', 'f81r', 'f82v', 'f106r', 'f107v']
usable = [f for f, p in PG.items() if p['cw'] >= 13 and p.get('gaps')]; rest = [f for f in usable if f not in FIVE]; dev = set(FIVE) | set(rest[0::2]); held = set(rest[1::2]); PAGES = dev if MODE == 'dev' else held
def load(p): return {int(r['id']): {k: float(v) for k, v in r.items() if k != 'id'} for r in csv.DictReader(open(p))}
R = load('work/T14_ink_v2.csv'); ok = [i for i, k in K.items() if k['f'] in PAGES and not (k['lg'] in ('r', 's') and k['fg'] in ('a', 'o'))]; V = ['E1', 'E2', 'E3', 'E4', 'E5']
def auc(a, b):
    x = np.concatenate([a, b]); o = np.argsort(x, kind='mergesort'); xs = x[o]; rk = np.empty(len(x)); i = 0
    while i < len(xs):
        j = i
        while j + 1 < len(xs) and xs[j + 1] == xs[i]: j += 1
        rk[o[i:j + 1]] = (i + j) / 2 + 1; i = j + 1
    return (rk[:len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b))
def spear(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b)); return float(np.corrcoef(ra, rb)[0, 1])
def summ(ids_c, ids_m, v, seed=0, B=600):
    rng = np.random.default_rng(seed); pages = sorted(PAGES); pi = {f: n for n, f in enumerate(pages)}; g = lambda i: R[i][v + '_gap'] / PG[K[i]['f']]['cw']
    c = [(pi[K[i]['f']], g(i)) for i in ids_c if g(i) == g(i)]; m = [(pi[K[i]['f']], g(i)) for i in ids_m if g(i) == g(i)]; cp, cv = map(np.array, zip(*c)); mp, mv = map(np.array, zip(*m)); D = np.median(mv) - np.median(cv); ds = []
    ci = [np.where(cp == k)[0] for k in range(len(pages))]; mi = [np.where(mp == k)[0] for k in range(len(pages))]
    for _ in range(B):
        pk = rng.integers(0, len(pages), len(pages)); a = np.concatenate([ci[k] for k in pk]); b = np.concatenate([mi[k] for k in pk]); ds.append(np.median(mv[b]) - np.median(cv[a]))
    return dict(n_c=len(cv), n_m=len(mv), median_c=round(float(np.median(cv)), 3), median_m=round(float(np.median(mv)), 3), D=round(float(D), 3), se=round(float(np.std(ds)), 3), ratio=round(float(D / np.std(ds)), 1), auc=round(float(auc(mv, cv)), 4))
res = {'pages': sorted(PAGES), 'breaks': len(ok)}; print(MODE, 'pages', len(PAGES), 'breaks', len(ok)); doubt = [i for i in ok if K[i]['mark'] == 2]; plain = [i for i in ok if K[i]['mark'] == 1]; pages = sorted(PAGES); odd = set(pages[1::2])
for v in V:
    r = dict(failed=round(float(np.mean([R[i][v + '_gap'] != R[i][v + '_gap'] for i in ok])), 4)); r['doubtful against plain'] = summ(doubt, plain, v, 1); r['negative: plain, odd against even pages'] = summ([i for i in plain if K[i]['f'] in odd], [i for i in plain if K[i]['f'] not in odd], v, 2)
    good = [i for i in ok if R[i][v + '_gap'] == R[i][v + '_gap']]; r['rank correlation with atlas width (information only)'] = round(spear([R[i][v + '_gap'] / PG[K[i]['f']]['cw'] for i in good], [K[i]['box_page'] for i in good]), 3); res[v] = r
    a, b = r['doubtful against plain'], r['negative: plain, odd against even pages']; print(f"{v}: failed {100 * r['failed']:.1f}% | doubtful {a['median_c']:.2f} against plain {a['median_m']:.2f}, D {a['D']:+.3f} (SE {a['se']:.3f}, {a['ratio']}), AUC {a['auc']:.3f} | negative D {b['D']:+.3f} (SE {b['se']:.3f}) | rank correlation with box width {r['rank correlation with atlas width (information only)']}")
json.dump(res, open(OUT, 'w'), indent=1)
