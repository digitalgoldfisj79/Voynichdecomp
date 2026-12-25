"""T8 tables: rebuilds every reported figure from the saved result files, adds one unregistered yardstick (own-word link of the designed
field codes, same functions as s60), writes CSVs, README and the results pickle.   Usage: python3 -I s62_tables.py"""
import sys, json, csv, pickle, collections, statistics as st, math, os
import numpy as np
src = open('scripts/s60_yardstick.py').read().split("\nTEXTS = ")[0]; sys.argv = ['s60', '/dev/null']; ns = {'__name__': 'Y'}; exec(compile(src, 's60_head', 'exec'), ns); arrays, table = ns['arrays'], ns['table']
src = open('scripts/s53_tree.py').read().split("\nif __name__ == '__main__':\n")[0]; sys.argv = ['s53', 'vms', '/dev/null', '0.05']; ns2 = {'__name__': 'T'}; exec(compile(src, 's53_head', 'exec'), ns2); bundle_lang = ns2['bundle_lang']
OUTD = 'out/pieces3'; os.makedirs(OUTD, exist_ok=True)
C = json.load(open('work/s56_vms.json')); Kn = json.load(open('work/s56_known.json')); R = json.load(open('work/s57_follows.json')); E = json.load(open('work/s57_entropies.json'))['entropies']
N = json.load(open('work/s58_naive.json')); B = {}; 
for l in open('work/s59_bound.jsonl'): b = json.loads(l); B[b['name']] = b
Y = json.load(open('work/s60_yardstick.json'))
# unregistered yardstick: designed field codes, own-word link (no word order by construction)
extra = {}
for nm, sd, rho in (('bundle language C1, 100% free', 20267301, 1.0), ('bundle language C1, 60% free', 20267301, 0.6), ('bundle language C2, 60% free', 20267401, 0.6), ('bundle language C1, fixed table', 20267301, 0.0)):
    toks, cuts, sizes = bundle_lang(sd, 7000, rho); ws = [''.join(w) for w in toks]; lines = [ws[i:i + 6] for i in range(0, len(ws), 6)]; pages = [lines[i:i + 13] for i in range(0, len(lines), 13)]
    D = arrays(pages); extra[nm] = dict(info=D['info'], table=table(D, 20268800 + len(extra)))
Y.update(extra)
gen = [k for k in Y if k.startswith('generator')]; period = [k for k in Y if '(' in k and not k.startswith('bundle')]; rows = []
def cellv(t, f, k): return t[f][k]['excess']
with open(f'{OUTD}/T8_period_yardstick.csv', 'w', newline='') as fh:
    w = csv.writer(fh); w.writerow(['text', 'words', 'pages', 'words_per_line', 'feature', 'entropy_bits', 'place_in_line', 'place_z', 'page', 'page_z', 'after_word_before', 'after_z', 'own_word', 'own_z', 'own_over_after'])
    for name, d in Y.items():
        for f in ('first 1', 'first 2'):
            t = d['table'][f]; a, o = t['after the word before']['excess'], t['own word']['excess']
            w.writerow([name, d['info']['words'], d['info']['pages'], d['info']['words_per_line'], f, t['entropy'], t['place in line']['excess'], t['place in line']['z'], t['page']['excess'], t['page']['z'], a, t['after the word before']['z'], o, t['own word']['z'], round(o / a, 2) if a > 0.001 else ''])
print('=== period yardstick (excess bits) ===')
for name, d in Y.items():
    t1, t2 = d['table']['first 1'], d['table']['first 2']; a1, o1, a2, o2 = t1['after the word before']['excess'], t1['own word']['excess'], t2['after the word before']['excess'], t2['own word']['excess']
    print(f"{name[:44]:44s} first1 place {t1['place in line']['excess']:+.3f} page {t1['page']['excess']:+.3f} after {a1:+.3f} own {o1:+.3f} (z {t1['own word']['z']:+.0f}) ratio {o1 / a1 if a1 > 0.001 else float('nan'):5.1f} | first2 place {t2['place in line']['excess']:+.3f} page {t2['page']['excess']:+.3f} after {a2:+.3f} own {o2:+.3f} ratio {o2 / a2 if a2 > 0.001 else float('nan'):4.1f} | after2/after1 {a2 / a1 if a1 > 0.001 else float('nan'):4.1f}")
g = lambda f, k: [Y[x]['table'][f][k]['excess'] for x in gen]; p = lambda f, k: [Y[x]['table'][f][k]['excess'] for x in period]; h = lambda f, k: Y['herbal A']['table'][f][k]['excess']
summ = {}
for f in ('first 1', 'first 2'):
    for k in ('place in line', 'page', 'after the word before', 'own word'):
        summ[f'{f} | {k}'] = dict(herbal_A=h(f, k), generator_mean=round(st.mean(g(f, k)), 4), generator_sd=round(st.stdev(g(f, k)), 4), period_min=min(p(f, k)), period_max=max(p(f, k)), period=dict(zip(period, p(f, k))))
        print(f"{f} | {k:22s} herbal A {h(f, k):+.3f} | generator {st.mean(g(f, k)):+.3f} (SD {st.stdev(g(f, k)):.3f}) | period texts {min(p(f, k)):+.3f} to {max(p(f, k)):+.3f}")
ratio = {x: round(Y[x]['table']['first 1']['own word']['excess'] / Y[x]['table']['first 1']['after the word before']['excess'], 2) for x in ['herbal A'] + gen + period}; print('own / after-before ratio (first 1):', ratio)
ratio2 = {x: round(Y[x]['table']['first 2']['own word']['excess'] / Y[x]['table']['first 2']['after the word before']['excess'], 2) for x in ['herbal A'] + gen + period}; print('own / after-before ratio (first 2):', ratio2)
# registered readings of T8-D
a = summ['first 1 | after the word before']; reach = sum(v >= 0.5 * a['herbal_A'] for v in a['period'].values()); under = sum(v < 0.25 * a['herbal_A'] for v in a['period'].values()); junction = 'ORDINARY' if reach >= 2 else 'UNUSUAL' if under == 4 else 'between'
b = summ['first 1 | place in line']; reach_b = sum(v >= 0.5 * b['herbal_A'] for v in b['period'].values()); under_b = sum(v < 0.25 * b['herbal_A'] for v in b['period'].values()); place = 'ORDINARY' if reach_b >= 2 else 'UNUSUAL' if under_b == 4 else 'between'
c = summ['first 2 | page']; pagev = 'LIKE A REAL TEXT' if c['period_min'] <= c['herbal_A'] <= c['period_max'] else 'BELOW' if c['herbal_A'] < c['period_min'] else 'ABOVE'
lean = ratio['herbal A'] < 2 and all(ratio[x] > 4 for x in period)
print('READINGS: junction', junction, f'({reach} of 4 reach half)', '| place', place, f'({reach_b} reach half, {under_b} under a quarter)', '| page', pagev, '| leaning claim made:', lean)
# seed check
orig = {}
for f in ('work/s55_vms_a.jsonl', 'work/s55_vms_b.jsonl'):
    for l in open(f): r = json.loads(l); orig[r['k']] = {p_: (s, k) for p_, s, k in r['nodes']}
new = collections.defaultdict(dict)
for l in open('work/s61_seedcheck.jsonl'): r = json.loads(l); new[r['k']][r['base']] = {p_: (s, k, b_) for p_, s, k, b_ in r['nodes']}
kept = lambda d, p_: bool(d.get(p_, (None, False))[1]); seed = {}
for node in ('root', 'L', 'LL', 'R', 'RR'):
    per = [sum([kept(orig[k], node)] + [kept(new[k][b_], node) for b_ in sorted(new[k])]) for k in sorted(orig)]; bad = [k for k in sorted(orig) if not kept(orig[k], node)]
    seed[node] = dict(first_start_kept=sum(kept(orig[k], node) for k in orig), recovered=sum(1 for k in bad if any(kept(new[k][b_], node) for b_ in new[k])), not_kept_first=len(bad), kept_all_fits=sum(per), fits=60, halves_3of3=sum(x == 3 for x in per), halves_0of3=sum(x == 0 for x in per), halves_mixed=sum(0 < x < 3 for x in per))
bothR = [new[k][b_]['R'][2] for k in new for b_ in new[k] if 'R' in new[k][b_]]; keptR = [new[k][b_]['R'][2] for k in new for b_ in new[k] if 'R' in new[k][b_] and new[k][b_]['R'][1]]; failR = [x for x in bothR if x < 0.2]
seed['R_two_part_share_when_kept'] = (min(keptR), round(st.median(keptR), 3), max(keptR)); seed['R_two_part_share_when_not'] = (min(failR), round(st.median(failR), 3), max(failR)); print('seed check:', json.dumps(seed))
with open(f'{OUTD}/T8_seedcheck.csv', 'w', newline='') as fh:
    w = csv.writer(fh); w.writerow(['node', 'kept_first_start_of_20', 'not_kept_first', 'recovered_from_new_start', 'kept_over_60_fits', 'halves_kept_3_of_3', 'halves_kept_0_of_3', 'halves_mixed'])
    for node in ('root', 'L', 'LL', 'R', 'RR'): s = seed[node]; w.writerow([node, s['first_start_kept'], s['not_kept_first'], s['recovered'], s['kept_all_fits'], s['halves_3of3'], s['halves_0of3'], s['halves_mixed']])
with open(f'{OUTD}/T8_decided_share_known_answers.csv', 'w', newline='') as fh:
    w = csv.writer(fh); w.writerow(['text', 'trees', 'words', 'types', 'pages', 'fields_per_tree', 'decided_share', 'positions_decided', 'consensus_cuts_per_vord', 'root_score', 'cuts_right', 'cuts_found', 'node_kept'])
    for nm, b in B.items(): w.writerow([nm, b['trees'], b['tokens'], b['types'], b['pages'], json.dumps(b['leaves']), b['decided_share'], b['positions_decided'], b['consensus_cuts_per_vord'], b['root_score'], b.get('cut_precision', ''), b.get('cut_recall', ''), json.dumps(b['node_kept'])])
with open(f'{OUTD}/T8_plain_baseline.csv', 'w', newline='') as fh:
    w = csv.writer(fh); w.writerow(['feature', 'entropy_bits', 'context', 'manuscript_excess_bits', 'z', 'generator_mean', 'generator_sd', 'more_than_generator', 'less_than_generator'])
    for f, cc in N['vms'].items():
        for k, v in cc.items():
            if k != 'entropy': gg = N['generator'][f][k]; w.writerow([f, cc['entropy'], k, v['excess'], v['z'], gg['mean'], gg['sd'], v['more_than_generator'], v['less_than_generator']])
pickle.dump(dict(consensus_vms=C, consensus_known=Kn, follows=R, field_entropies=E, plain=N, bound=B, yardstick=Y, summary=summ, ratio_first1=ratio, ratio_first2=ratio2, readings=dict(junction=junction, place=place, page=pagev, leaning=lean), seedcheck=seed), open('work/T8_results.pkl', 'wb'))
json.dump(dict(summary=summ, ratio_first1=ratio, ratio_first2=ratio2, readings=dict(junction=junction, place=place, page=pagev, leaning=lean), seedcheck=seed, extra={k: {f: {kk: (vv['excess'] if isinstance(vv, dict) else vv) for kk, vv in v['table'][f].items()} for f in ('first 1', 'first 2')} for k, v in extra.items()}), open('work/s62_summary.json', 'w'), indent=1, ensure_ascii=False)
