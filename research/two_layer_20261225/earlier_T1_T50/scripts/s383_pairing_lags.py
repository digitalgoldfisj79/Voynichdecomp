"""T47 fourth count: lines or runs. Correlation of length at lags 1..8 for pairs in the same line and pairs in different lines.  Usage: python3 -I s383_pairing_lags.py"""
import os, re, json, pickle, numpy as np
os.chdir('/home/claude'); ns = {}; exec(open('scripts/s382_pairing_parts.py').read().split("lag1 = lambda")[0], ns); parse, okw = ns['parse'], ns['okw']; out = {}
for sec in ('herbalB', 'herbalA'):
    W, O, lid, pid = [], [], [], []; k = 0
    for pi, pg in enumerate(pickle.load(open(f'work/T37/real_{sec}.pkl', 'rb'))['BUILT']):
        for l in pg['lines']:
            for w in l['vords']:
                if okw(w): W.append(len(w)); O.append(len(parse(w)[1])); lid.append(k); pid.append(pi)
            k += 1
    W, O, lid, pid = map(np.array, (W, O, lid, pid)); res = {}
    for name, x in (('whole vord', W.astype(float)), ('opening', O.astype(float))):
        z = (x - x.mean()) / x.std(); rows = []
        for lag in range(1, 9):
            a, b = z[:-lag], z[lag:]; same = lid[:-lag] == lid[lag:]; page = pid[:-lag] == pid[lag:]; diff = (~same) & page
            rows.append(dict(lag=lag, same_line=float((a[same] * b[same]).mean()), n_same=int(same.sum()), other_line=float((a[diff] * b[diff]).mean()), n_other=int(diff.sum()), se_other=float((a[diff] * b[diff]).std() / np.sqrt(diff.sum()))))
        res[name] = rows; print(f"\n{sec} {name}\n  lag        " + ' '.join(f"{r['lag']:7d}" for r in rows) + "\n  same line  " + ' '.join(f"{r['same_line']:+7.3f}" for r in rows) + "\n  other line " + ' '.join(f"{r['other_line']:+7.3f}" for r in rows) + "\n  (SE other) " + ' '.join(f"{r['se_other']:7.3f}" for r in rows) + "\n  n same/oth " + ' '.join(f"{r['n_same']:>4d}/{r['n_other']:<4d}"[:9].rjust(9) for r in rows))
        s = np.mean([r['same_line'] for r in rows[1:4]]); o = np.mean([r['other_line'] for r in rows[1:4]]); res[name + ' lags 2-4'] = dict(same=float(s), other=float(o), ratio=float(o / s)); print(f"  lags 2 to 4: same line {s:+.3f}, other line {o:+.3f}, ratio {o / s:.2f}")
    out[sec] = res
json.dump(out, open('work/T47/pairing_lags.json', 'w'), indent=1)
