"""T35: every link on one scale: share lost at a real dip = slope / (mean strength - slope x mean chance), delta-method SE.  Corrects T34, whose slope was read as the share itself (it is measured against the average strength, not the strength without a dip)."""
import json, math
A = json.load(open('work/T35/ab_side.json')); E = json.load(open('work/T35/extend_real.json')); B = json.load(open('work/T35/beyond_real.json')); out = []
def sh(g, se, pb): d = 1 - g * pb; return g / d, se / d ** 2, (g - 1.96 * se) / (1 - (g - 1.96 * se) * pb), (g + 1.96 * se) / (1 - (g + 1.96 * se) * pb)
for r in ('T34', 'new', 'T34 all labels', 'new all labels', 'away'):
    pb = {'T34': .22, 'new': .22, 'T34 all labels': .20, 'new all labels': .19, 'away': .21}[r]
    for t in ('all openings', '(A) only the choice between qo- and o-', '(B) openings other than qo- and o-', '(B2) qo- and o- counted as one'): b, se, n = A[f'{r} | {t}']; out.append((t, r, n, *sh(b[1] / b[0], se[1] / b[0], pb)))
for k, v in B.items():
    if len(v) > 3: out.append((k.split(' | ')[0], k.split(' | ')[1], 11373, *sh(v[0], v[1], v[3])))
for k, v in E.items():
    if len(v) > 3: out.append((k.split(' | ')[0] + ' (second look)', k.split(' | ')[1], 17502, *sh(v[0], v[1], v[3])))
json.dump(out, open('work/T35/shares.json', 'w'), indent=1)
for o in out:
    if ('T34' in o[1] and 'labels' not in o[1]) or 'MAIN' in o[1] or o[1] in ('new', 'away'): print(f'{o[0]:44s} {o[1]:26s} n {o[2]:5d} share lost {o[3]:+.2f} (SE {o[4]:.2f}; 95% {o[5]:+.2f} to {o[6]:+.2f})')
q = next(o for o in out if o[0].startswith('(A)') and o[1] == 'T34')
for tag in ('C', 'Dtall', 'Dall', 'ALL'): r = next(o for o in out if o[0] == f'{tag} (second look)' and 'MAIN' in o[1]); r1 = next(o for o in out if o[0] == tag and 'MAIN' in o[1]); print(f'q- choice minus {tag}: second look {q[3] - r[3]:+.2f} (SE {math.hypot(q[4], r[4]):.2f}; {(q[3] - r[3]) / math.hypot(q[4], r[4]):+.1f} SE); as registered {q[3] - r1[3]:+.2f} (SE {math.hypot(q[4], r1[4]):.2f}; {(q[3] - r1[3]) / math.hypot(q[4], r1[4]):+.1f} SE)')
