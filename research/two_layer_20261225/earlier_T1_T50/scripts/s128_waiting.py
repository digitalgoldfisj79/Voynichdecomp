"""T19-D: how late entries are written in Notation One, and what a waiting limit does to the scorecard.
Part 1 counts lateness (written place minus source place) in rebuilt draws (no limit; at most 8 late; at most 3 late).  Part 2 reads the s120 scorecard files of the fifteen draws.
Usage: python3 -I s128_waiting.py      needs: builds and s120 files for tags n1, n1s1-4 (no limit), late8_0-4, late3_0-4"""
import json, pickle, re, os, csv, subprocess, collections, statistics as st, sys
sys.argv = ['x']; src = open('scripts/s124_one_summary.py').read().split("\nD = ('n1'")[0]; exec(src); SEEDS = (20261222, 1, 2, 3, 4)
late = {}
for nm, lim in (('no limit', ''), ('at most 8 late', '8'), ('at most 3 late', '3')):
    r = []
    for s in SEEDS:
        pk = f'/tmp/s128_{lim or "none"}_{s}.pkl'; subprocess.run(['python3', '-I', 'scripts/s123_notation_one.py', str(s), pk, '4', '1', '8', 'mod'] + ([lim] if lim else []), check=True, stdout=subprocess.DEVNULL); B = pickle.load(open(pk, 'rb')); W = B['WAIT']; num = {x: i + 1 for i, x in enumerate(B['SIGNS'])}; d = [k - p for _, k, p, _ in W]; last = {}
        for pi, k, p, x in W: last[pi] = max(last.get(pi, 0), k)
        foot = [num[x] > 12 for pi, k, p, x in W if last[pi] - k < 5]; body = [num[x] > 12 for pi, k, p, x in W if last[pi] - k >= 5]; r.append((sum(x > 3 for x in d) / len(d), sum(x > 10 for x in d) / len(d), max(d), sum(foot) / len(foot), sum(body) / len(body)))
    late[nm] = dict(more_than_3_late=(round(st.mean(x[0] for x in r), 4), round(st.stdev(x[0] for x in r), 4)), more_than_10_late=(round(st.mean(x[1] for x in r), 4), round(st.stdev(x[1] for x in r), 4)), worst=max(x[2] for x in r), rare_signs_last_five_vords=(round(st.mean(x[3] for x in r), 4), round(st.stdev(x[3] for x in r), 4)), rare_signs_elsewhere=round(st.mean(x[4] for x in r), 4)); print(nm, late[nm])
sets = {'no limit': (['n1', 'n1s1', 'n1s2', 'n1s3', 'n1s4'], ['work/T19_build.pkl'] + [f'work/T19_build_s{i}.pkl' for i in (1, 2, 3, 4)]), 'at most 8 late': ([f'late8_{i}' for i in range(5)], [f'work/T19_build_late8_{i}.pkl' for i in range(5)]), 'at most 3 late': ([f'late3_{i}' for i in range(5)], [f'work/T19_build_late3_{i}.pkl' for i in range(5)])}
HA = json.load(open('work/s124_one_summary.json'))['herbal_A']; HA['follows'] = 0.057; HA['start'] = 0.059
band = dict(root=(0.4, 9), decided=(0, 0.45), join=(0.07, 0.21), line=(0.05, 0.15), page2=(0.09, 0.27), own1=(0, 0.20), glue=(0.6, 1.3), order_p=(0.05, 1), types=(1589.25, 2648.75), once=(0.517, 0.861), top10=(0.1478, 0.2463)); NM = dict(root='First cut: root score', decided='Deeper cuts the same in every half', join='Join, one glyph unit (bits)', line='Place in line (bits)', page2='Page link, two units (bits)', own1='Own vord, start against end (bits)', glue='Free combination (GLUE)', order_p='Pair order, family-wise p', types='Vord types', once='Share of types seen once', top10='Ten commonest vords, share', page1='Not registered: page link, one unit (bits)', adj='Not registered: adjacent repeats', follows='Not registered: last glyph before x what follows the start (bits)', start='Not registered: last glyph before x start string (bits)')
out = {}
for nm, (tags, pk) in sets.items():
    R_ = [row(t) for t in tags]; sp = [split(p)[0] for p in pk]; d = {k: [r[k] for r in R_] for k in list(band) + ['page1', 'adj']}; d['follows'] = [x['what follows the start'][0] for x in sp]; d['start'] = [x['start string'][0] for x in sp]; out[nm] = {k: (round(st.mean(v), 4), round(st.stdev(v), 4), [round(x, 4) for x in v]) for k, v in d.items()}
os.makedirs('out/notation_one_corrected', exist_ok=True); w = csv.writer(open('out/notation_one_corrected/T19D_scorecard.csv', 'w', newline='')); w.writerow(['row', 'herbal A'] + [f'{n}: {x}' for n in sets for x in ('mean of five draws', 'SD')] + ['registered band', 'at most 3 late: outcome'])
w.writerow(['Read-back of entry and leader', 'n/a'] + ['6465 of 6465', ''] * 3 + ['100%', 'LANDS'])
for k in NM: ok_ = '' if k not in band else 'LANDS' if band[k][0] <= out['at most 3 late'][k][0] <= band[k][1] else 'MISSES'; w.writerow([NM[k], round(HA.get(k, float('nan')), 4)] + [x for n in sets for x in out[n][k][:2]] + ['' if k not in band else f'{band[k][0]} to {band[k][1]}', ok_]); print(f"{NM[k]:62s} herbal A {HA.get(k, float('nan')):.3f} | " + ' | '.join(f"{n} {out[n][k][0]:.3f} ({out[n][k][1]:.3f})" for n in sets), '|', ok_)
json.dump(dict(lateness=late, scorecard=out), open('work/s128_waiting.json', 'w'), indent=1)
