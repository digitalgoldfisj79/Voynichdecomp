"""T47 follow-up: (1) what goes with a line's mean vord length in the manuscript; (2) the length-pairing count on every period text on disk whose written lines are kept.  Usage: python3 -I s381_pairing_texts.py"""
import os, re, json, pickle, random, collections, numpy as np
os.chdir('/home/claude'); rnd = random.Random(20261223); okw = lambda w: re.fullmatch(r'[a-z]+', w) is not None
def lag1(x): x = np.asarray(x, float); return float(np.corrcoef(x[:-1], x[1:])[0, 1])
# (1) manuscript lines
out = {}
for sec in ('herbalB', 'herbalA'):
    rows = []
    for pg in pickle.load(open(f'work/T37/real_{sec}.pkl', 'rb'))['BUILT']:
        L = [[len(w) for w in l['vords'] if okw(w)] for l in pg['lines']]; n = len(L)
        for i, (ln, l) in enumerate(zip(L, pg['lines'])):
            if len(ln) >= 3: rows.append((np.mean(ln), np.mean(ln[1:]), 1.0 if l['pf'] else 0.0, len(ln), i / max(1, n - 1), sum(ln)))
    A = np.array(rows); y = A[:, 0]; r2 = lambda X, y=y: float(1 - np.sum((y - np.c_[np.ones(len(y)), X] @ np.linalg.lstsq(np.c_[np.ones(len(y)), X], y, rcond=None)[0]) ** 2) / np.sum((y - y.mean()) ** 2))
    out[sec] = dict(lines=len(A), mean_first_lines=float(y[A[:, 2] == 1].mean()), mean_other_lines=float(y[A[:, 2] == 0].mean()), n_first=int((A[:, 2] == 1).sum()), r_vords_in_line=float(np.corrcoef(y, A[:, 3])[0, 1]), r_place_on_page=float(np.corrcoef(y, A[:, 4])[0, 1]),
                    r2_paragraph_first=r2(A[:, [2]]), r2_vords_in_line=r2(A[:, [3]]), r2_place_on_page=r2(A[:, [4]]), r2_all_three=r2(A[:, 2:5]), r2_all_three_first_vord_left_out=r2(A[:, 2:5], A[:, 1]))
    print(sec, {k: round(v, 3) if isinstance(v, float) else v for k, v in out[sec].items()})
# (2) period texts with written lines
T = pickle.load(open('work/T28_texts.pkl', 'rb'))['T']; rows = []
for name, t in T.items():
    L = [[len(w) for w in ln] for b in t['blocks'] for ln in b if ln]; flat = [x for ln in L for x in ln]
    if len(flat) < 1500: continue
    base = lag1(flat); sh = [lag1([x for ln in L for x in rnd.sample(ln, len(ln))]) for _ in range(30)]; lm = [np.mean(ln) for ln in L if len(ln) >= 3]; n = [len(ln) for ln in L if len(ln) >= 3]
    ex = [float(np.std([np.mean(rnd.sample(flat, k)) for k in n])) for _ in range(10)] if len(n) > 20 else [float('nan')]
    rows.append(dict(name=name, group=name[:3], words=len(flat), lines=len(L), words_per_line=len(flat) / len(L), as_written=base, inside_line_shuffle=float(np.mean(sh)), shuffle_sd=float(np.std(sh, ddof=1)), sd_line_means=float(np.std(lm)) if lm else float('nan'), sd_if_random=float(np.mean(ex)), sd_ratio=float(np.std(lm) / np.mean(ex)) if lm else float('nan')))
out['texts'] = rows; json.dump(out, open('work/T47/pairing_texts.json', 'w'), indent=1)
print(len(rows), 'texts of 1,500 words or more, of', len(T))
for g in ['ALL'] + sorted({r['group'] for r in rows}):
    R = [r for r in rows if g == 'ALL' or r['group'] == g]; a = np.array([r['as_written'] for r in R]); s = np.array([r['inside_line_shuffle'] for r in R]); q = np.array([r['sd_ratio'] for r in R])
    print(f"{g:4s} n {len(R):3d} | as written median {np.median(a):+.3f} (range {a.min():+.3f} to {a.max():+.3f}) | after inside-line shuffle median {np.median(s):+.3f} (max {s.max():+.3f}); at +0.057 or more: {int((s >= 0.057).sum())}; at +0.114 or more: {int((s >= 0.114).sum())} | SD of line means / random: median {np.nanmedian(q):.2f} (max {np.nanmax(q):.2f}); words per line median {np.median([r['words_per_line'] for r in R]):.1f}")
for r in sorted(rows, key=lambda r: -r['inside_line_shuffle'])[:8]: print(f"   top: {r['name'][:50]:50s} as written {r['as_written']:+.3f} | shuffled inside line {r['inside_line_shuffle']:+.3f} | SD ratio {r['sd_ratio']:.2f} | {r['words']} words, {r['words_per_line']:.1f} a line")
for r in rows:
    if r['group'] in ('GEO', 'NUR', 'ENI', 'BAL'): print(f"   {r['name'][:50]:50s} as written {r['as_written']:+.3f} | shuffled inside line {r['inside_line_shuffle']:+.3f} | SD ratio {r['sd_ratio']:.2f} | {r['words']} words, {r['words_per_line']:.1f} a line")
