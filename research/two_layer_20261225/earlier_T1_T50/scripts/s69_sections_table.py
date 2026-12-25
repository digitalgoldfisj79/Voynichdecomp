"""T9 tables: section comparison with jackknife standard errors, pairwise differences, registered readings, yardsticks and the doubtful-space bound.
All figures read from work/s68_vms.json, work/s68_ref.json, work/s70_join_doubtful.json.   Usage: python3 -I s69_sections_table.py"""
import json, csv, math, itertools, statistics as st, os, pickle
V = json.load(open('work/s68_vms.json')); R = json.load(open('work/s68_ref.json')); Dj = json.load(open('work/s70_join_doubtful.json')); OUTD = 'out/sections'; os.makedirs(OUTD, exist_ok=True)
SEC = ['herbal A', 'herbal B', 'balneological', 'recipes']; KEYS = ['join 1', 'place', 'place share', 'own 1', 'block 2', 'block 1', 'page 2', 'join 2', 'own 2', 'depth']
period = [k for k in R if not k.startswith('generator')]; prose = period[:3]; gh = [k for k in R if k.startswith('generator herbal')]; gb = [k for k in R if k.startswith('generator balneological')]
rng = lambda ks, q: (min(R[k]['links'][q]['excess'] for k in ks), max(R[k]['links'][q]['excess'] for k in ks)); ms = lambda ks, q: (st.mean(R[k]['links'][q]['excess'] for k in ks), st.stdev(R[k]['links'][q]['excess'] for k in ks))
with open(f'{OUTD}/T9_sections.csv', 'w', newline='') as fh:
    w = csv.writer(fh); w.writerow(['measure'] + [f'{s} ({V[s]["info"]["vords"]} vords, {V[s]["info"]["pages"]} pages)' for s in SEC] + [f'{s} SE' for s in SEC] + ['period min', 'period max', 'period prose max', 'generator herbal mean', 'generator herbal SD', 'generator balneological mean', 'generator balneological SD'])
    for q in KEYS:
        if q == 'depth': g1 = g2 = (float('nan'), float('nan'))
        else: g1, g2 = ms(gh, q), ms(gb, q)
        w.writerow([q] + [V[s]['links'][q]['excess'] for s in SEC] + [V[s]['se'][q] for s in SEC] + [round(x, 4) for x in rng(period, q)] + [round(rng(prose, q)[1], 4), round(g1[0], 4), round(g1[1], 4), round(g2[0], 4), round(g2[1], 4)])
diffs = []
with open(f'{OUTD}/T9_section_differences.csv', 'w', newline='') as fh:
    w = csv.writer(fh); w.writerow(['measure', 'section a', 'section b', 'a', 'b', 'difference b-a', 'SE of difference', 'ratio', 'reading'])
    for q in ('join 1', 'place share', 'own 1', 'block 2', 'depth'):
        for a, b in itertools.combinations(SEC, 2):
            d = V[b]['links'][q]['excess'] - V[a]['links'][q]['excess']; se = math.hypot(V[a]['se'][q], V[b]['se'][q]); r = d / se; diffs.append((q, a, b, d, se, r)); w.writerow([q, a, b, V[a]['links'][q]['excess'], V[b]['links'][q]['excess'], round(d, 4), round(se, 4), round(r, 1), 'differs' if abs(r) >= 2 else 'Inconclusive at this power'])
print('=== sections (excess bits; jackknife SE) ===')
for q in KEYS: print(f"{q:12s} " + ' | '.join(f"{s} {V[s]['links'][q]['excess']:+.3f} ({V[s]['se'][q]:.3f})" for s in SEC) + f" || period {rng(period, q)[0]:+.3f} to {rng(period, q)[1]:+.3f}; prose max {rng(prose, q)[1]:+.3f}" + ('' if q == 'depth' else f" || gen herbal {ms(gh, q)[0]:+.3f} (SD {ms(gh, q)[1]:.3f}); gen baln {ms(gb, q)[0]:+.3f} (SD {ms(gb, q)[1]:.3f})"))
print('=== differences (b - a; ratio to SE) ===')
for q, a, b, d, se, r in diffs: print(f"{q:12s} {a:14s} -> {b:14s} {d:+.3f} (SE {se:.3f}) ratio {r:+.1f} {'' if abs(r) >= 2 else 'Inconclusive at this power'}")
pmin = rng(period, 'join 1')[0]; own_line = 0.5 * rng(period, 'own 1')[0]; share_line = 2 * rng(prose, 'place share')[1]; read = {}
for s in SEC:
    j, o, p = V[s]['links']['join 1']['excess'], V[s]['links']['own 1']['excess'], V[s]['links']['place share']['excess']; fails = [n for n, ok in (('join', j >= pmin), ('own vord', o <= own_line), ('place share', p >= share_line)) if not ok]; read[s] = 'PROFILE HOLDS' if not fails else 'fails: ' + ', '.join(fails)
print('lines: join >=', round(pmin, 3), '| own <=', round(own_line, 3), '| place share >=', round(share_line, 4), '| readings:', read)
print('=== doubtful spaces (ZL3b) ===')
with open(f'{OUTD}/T9_doubtful_spaces.csv', 'w', newline='') as fh:
    w = csv.writer(fh); w.writerow(['section', 'treatment', 'vords', 'doubtful share of spaces', 'join 1', 'place share', 'own 1', 'block 2', 'depth'])
    for k, d in Dj.items(): s, t = k.split(' | '); w.writerow([s, t, d['info']['vords'], d['doubtful_share'], d['links']['join 1'], d['links']['place share'], d['links']['own 1'], d['links']['block 2'], d['links']['depth']])
bound = {}
for s in SEC:
    a, j, k = (Dj[f'{s} | {t}']['links']['join 1'] for t in ('all', 'joined', 'skipped')); bound[s] = dict(all=a, joined=j, skipped=k, change_joined=round(100 * (j - a) / a, 1), change_skipped=round(100 * (k - a) / a, 1), doubtful=Dj[f'{s} | all']['doubtful_share']); print(s, bound[s])
for t in ('joined', 'skipped'):
    for s in SEC[1:]:
        d = Dj[f'{s} | {t}']['links']['join 1'] - Dj[f'herbal A | {t}']['links']['join 1']; se = math.hypot(V['herbal A']['se']['join 1'], V[s]['se']['join 1']); print(f"   {t}: {s} minus herbal A {d:+.3f} = {d / se:.1f} SEs of the slim difference")
pickle.dump(dict(sections=V, yardsticks=R, doubtful=Dj, differences=diffs, readings=read, bound=bound), open('work/T9_results.pkl', 'wb'))
