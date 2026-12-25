"""T28b/c summary against the registered B1-B5 and C1.  Usage: python3 s162_bounds_summary.py"""
import json, statistics as st, collections, numpy as np, csv
R = json.load(open('/home/claude/work/T28_bounds.json')); by = collections.defaultdict(list); [by[o['group']].append(o) for o in R]
def get(o, k): x = o[k]; return x['e'] if isinstance(x, dict) and 'e' in x else x['cut'] if isinstance(x, dict) and 'cut' in x else x
def collapse(rows, k):
    d = collections.defaultdict(list); out = []
    for o in rows: (d[o['corpus']] if o.get('corpus', '').startswith('Dutch') else out).append(get(o, k))
    return out + [st.mean(v) for v in d.values()]
order = ['verse by the line', "verse by an edition's lines", 'records', 'recipes cut one clause per line', 'recipes cut one clause per line (small or 13th c.)', 'verse written on', 'prose', 'charters', 'self-citation generator']
keys = ['slope', 'slope last', 'slope length', 'deep from start', 'deep from end', 'line start', 'line end', 'slope per bit of variety', 'width step']; HA = [o for o in R if o['group'] == 'HERBAL A'][0]
print('B1:'); [print(f"  {o['text']:55s} lines of 5+ {o['n5']:4d}  slope {o['slope']['e']:+.4f} ({o['slope']['sd']:.4f}; {o['slope']['z']:.1f} SD)") for o in R if o['group'] in ('HERBAL A', 'B1')]
for k in keys:
    print(f"\n{k}: HERBAL A {get(HA, k):+.4f}" + (f" ({HA[k]['sd']:.4f}; {HA[k]['z']:.1f} SD)" if isinstance(HA[k], dict) else '') + f" | Takahashi {get([o for o in R if o['group'] == 'HERBAL A'][1], k):+.4f}")
    for g in order:
        x = collapse(by[g], k)
        if x: h = get(HA, k); z3 = [o[k]['z'] for o in by[g]] if isinstance(by[g][0][k], dict) else None; print(f"   {g:52s} {len(x):3d}  median {st.median(x):+.4f}  range {min(x):+.4f} to {max(x):+.4f}  5-95% {np.quantile(x, .05):+.4f} to {np.quantile(x, .95):+.4f}  at or above herbal A {sum(v >= h for v in x):3d}" + (f"  3 SD {sum(v >= 3 for v in z3)}/{len(z3)}" if z3 else ''))
print('\nC1 the cut (bits; inside minus across, above rewraps):')
for g in ['HERBAL A'] + order:
    x = by[g]; z = [o['cut']['z'] for o in x]; print(f"   {g:52s} {len(x):3d}  median cut {st.median(o['cut']['cut'] for o in x):+.4f}  range {min(o['cut']['cut'] for o in x):+.4f} to {max(o['cut']['cut'] for o in x):+.4f} | at 2 SD {sum(v >= 2 for v in z)}/{len(z)} | at -2 SD {sum(v <= -2 for v in z)} | inside {st.median(o['cut']['inside'] for o in x):.4f} across {st.median(o['cut']['across'] for o in x):.4f} rewrapped inside {st.median(o['cut']['rew_inside'] for o in x):.4f} across {st.median(o['cut']['rew_across'] for o in x):.4f} | across pairs {int(st.median(o['cut']['n_cr'] for o in x))}")
for o in by['HERBAL A']: c = o['cut']; print('     ', o['text'], {a: round(b, 4) for a, b in c.items()})
print('\nB3 share of line breaks kept against slope (herbal A 0.0302):')
for g in ('verse by the line', 'records', 'recipes cut one clause per line'):
    for o in sorted(by[g], key=lambda o: -o['curve']['1.0']):
        c = o['curve']; xs = sorted(map(float, c)); ys = [c[f'{x:.1f}'] for x in xs]; h = 0.0302; s = None
        for i in range(len(xs) - 1):
            if ys[i] < h <= ys[i + 1]: s = xs[i] + (h - ys[i]) / (ys[i + 1] - ys[i]) * .2
        print(f"   {o['text'][:34]:34s} " + ' '.join(f'{y:+.4f}' for y in ys) + f"   reaches 0.030 at {'never' if s is None else f'{s:.0%}'}")
