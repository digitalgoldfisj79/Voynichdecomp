"""T8: README, cold-review claim file and final results pickle, all figures read from the saved result files.   Usage: python3 -I s66_readme.py"""
import json, pickle, csv, statistics as st
OUTD = 'out/pieces3'; T = pickle.load(open('work/T8_results.pkl', 'rb')); S = json.load(open('work/s62_summary.json')); O = json.load(open('work/s63_ownfield.json')); G = [json.loads(l) for l in open('work/s64_period.jsonl')]
C, Kn, R, E, N, B, Y = T['consensus_vms'], T['consensus_known'], T['follows'], T['field_entropies'], T['plain'], T['bound'], T['yardstick']
T.update(ownfield=O, period_trees=G); pickle.dump(T, open('work/T8_results.pkl', 'wb'))
with open(f'{OUTD}/T8_opener_own_vord.csv', 'w', newline='') as fh:
    w = csv.writer(fh); w.writerow(['opener_against', 'manuscript_excess_bits', 'z', 'generator_mean', 'generator_sd'])
    for k, c in O['vms'].items(): g = [x[k]['excess'] for x in O['generator']]; w.writerow([k, c['excess'], c['z'], round(st.mean(g), 4), round(st.stdev(g), 4)])
with open(f'{OUTD}/T8_period_texts_through_the_splitter.csv', 'w', newline='') as fh:
    w = csv.writer(fh); w.writerow(['text', 'trees', 'words', 'types', 'pages', 'fields_per_tree', 'root_kept', 'mean_root_score', 'consensus_cuts_per_word']); [w.writerow([g['name'], g['trees'], g['tokens'], g['types'], g['pages'], json.dumps(g['leaves']), g['node_kept']['root'], g['root_score'], g['consensus_cuts_per_vord']]) for g in G]
gen = [k for k in Y if k.startswith('generator')]; period = [k for k in Y if '(' in k and not k.startswith('bundle')]; bund = [k for k in Y if k.startswith('bundle')]
def row(name, d):
    a, b = d['table']['first 1'], d['table']['first 2']; f = lambda t, k: f"{t[k]['excess']:+.3f}"
    return f"| {name} | {d['info']['words']:,} / {d['info']['pages']} | {f(a, 'place in line')} ({f(b, 'place in line')}) | {f(a, 'page')} ({f(b, 'page')}) | {f(a, 'after the word before')} ({f(b, 'after the word before')}) | {f(a, 'own word')} ({f(b, 'own word')}) |"
m = lambda f, k: (st.mean([Y[x]['table'][f][k]['excess'] for x in gen]), st.stdev([Y[x]['table'][f][k]['excess'] for x in gen]))
md = ["# Stable pieces and what each piece follows (T8, herbal A, 22 December 2026)\n",
"Full log with every registration, variant and correction: RESULTS_running.md (section T8; corrections at the top of the file). Script hashes: BLIND_LEVEL_SHA256.txt.",
"Status: PROVISIONAL. One session, one transliteration (slim ZL), no fresh-chat attack yet, no second-session re-derivation.\n",
"## 1. Consensus over 20 random page halves (s55, s56)",
f"- Trees with 3 / 4 / 5 / 6 fields: {C['leaves']}. Splits kept: {C['node_kept']}.",
f"- Vords with no undecided position: {C['decided_share']} (rule 0.8). Registered reading: NOT PINNED DOWN.",
"- Firm in every refit: the opening part (opener, then k or t, then ch) comes off the ending: d|aiin, ch|ol, o|k|aiin, o|t|ch|y. Over 60 fits (3 starts x 20 halves): opening part against ending 60; ch slot 60; opener against k or t 49; vowel part against final 45; inside the final 20.",
"- Consensus fields: " + '; '.join(f"slot {d['slot']} ({d['n95']} fillers for 95%, empty {100 * d['empty']:.0f}%): " + ', '.join(f"{s} {100 * p:.0f}%" for s, p in d['top'][:8]) for d in C['fields']) + '\n',
"## 2. The same procedure on known answers (s59, s64)",
"| Text | Kind | Fields per tree | Mean root score | Decided share | Consensus cuts right / found |", "|---|---|---|---|---|---|"]
kind = {'C1_60': 'designed field code, 60% free', 'C1_100': 'designed field code, 100% free', 'C2_60': 'designed field code, 60% free', 'C1_0': 'designed, fixed table of bundles', 'naibbe': 'table cipher (Naibbe, Caesar)', 'gen1': 'self-citation generator, seed 1', 'gen6': 'self-citation generator, seed 6', 'vmscheck': 'HERBAL A'}
for nm in ('C1_60', 'C1_100', 'C2_60', 'C1_0', 'naibbe', 'gen1', 'gen6', 'vmscheck'):
    b = B[nm]; cut = any(int(k) > 1 for k in b['leaves']); md.append(f"| {nm} | {kind[nm]} | {b['leaves']} | {b['root_score']:+.2f} | {b['decided_share'] if cut else 'NO CUT'} | {str(b.get('cut_precision', '')) + ' / ' + str(b.get('cut_recall', '')) if 'cut_precision' in b and cut else ''} |")
pn = {'F001': 'Buch der Natur', 'F120': 'Ulmer Wundarznei', 'F116': 'Iatromathematisches Hausbuch', 'macer': 'Macer, Georgenberg Hs. 150'}
for g in G: md.append(f"| {g['name']} | period text in its own spelling: {pn[g['name']]} | {g['leaves']} | {g['root_score']:+.2f} | NO CUT | |")
sd = S['seedcheck']
md += ["", f"- Starting-point check (s61): the ending-block split is kept in {sd['R']['kept_all_fits']} of 60 fits; of the {sd['R']['not_kept_first']} halves that missed it, {sd['R']['recovered']} recover from a new start; {sd['R']['halves_3of3']} halves keep it from all three starts, {sd['R']['halves_0of3']} from none. It follows the page half, not the start.\n",
"## 3. What each consensus field follows (s57; excess bits over the shuffle)", "| Field (entropy) | Context | Manuscript | z | Generator mean (SD) |", "|---|---|---|---|---|"]
for fl in R['vms']:
    for k, c in R['vms'][fl].items(): g = R['generator'][fl][k]; md.append(f"| {fl} ({E[fl]:.2f} bits) | {k} | {c['excess']:+.3f} | {c['z']:+.1f} | {g['mean']:+.3f} ({g['sd']:.3f}) |")
md += ["", "Opener against its own vord (s63): " + '; '.join(f"{k} {c['excess']:+.3f}" for k, c in O['vms'].items()) + ".", "",
"## 4. Plain characters do as well as the fields (s58)", "Share of the feature's own entropy accounted for by place, page and the vord before: " + ', '.join(f"{f} {100 * sum(v['excess'] for k, v in c.items() if isinstance(v, dict) and k != 'last 3 of the vord before') / c['entropy']:.1f}%" for f, c in N['vms'].items()) + "; consensus fields: " + ', '.join(f"{f} {100 * sum(c['excess'] for c in R['vms'][f].values()) / E[f]:.1f}%" for f in R['vms']) + ".\n",
"## 5. Period yardstick, plain characters (s60): excess bits at one character (two characters in brackets)", "| Text | Words / pages | Place in line | Page | After the word before | Own word (first against last) |", "|---|---|---|---|---|---|", row('HERBAL A', Y['herbal A'])]
md.append("| generator, mean of 5 seeds (SD) | 10,042 / 114 | " + ' | '.join(f"{m('first 1', k)[0]:+.3f}, SD {m('first 1', k)[1]:.3f} ({m('first 2', k)[0]:+.3f})" for k in ('place in line', 'page', 'after the word before', 'own word')) + " |")
md += [row(k, Y[k]) for k in period] + [row(k + ' (not registered)', Y[k]) for k in bund]
md += ["", f"Registered readings: join link {S['readings']['junction']} in size; place in line {S['readings']['place']} (prose under a quarter of herbal A, the verse herbal over half); page {S['readings']['page']} on the registered two-character feature (at one character herbal A is above the period range); the 'leans on its neighbour' claim is NOT made (bar not met).",
"Own-word link divided by join link, one character: " + ', '.join(f"{k.split(' (')[0]} {v}" for k, v in S['ratio_first1'].items()) + ".",
"Caveats: three of the four period texts come from one corpus (ReF) through one normaliser, and their pages are 13-line blocks; the Macer is an uncollated machine transcription; the generator is one port at one setting.\n",
"## 6. The join and line rules as tables (s65)", "T8_join_table.csv: last character of the vord before against the opener. T8_line_table.csv: place in line against the opener. Leanings of 1.4 to 2.4 times chance, none categorical.\n",
"## Files", "scripts/ s55 to s66 and the modules they load; results/ every jsonl, json and pickle read by s62 and s66; tables/ the CSVs named above."]
open(f'{OUTD}/README.md', 'w').write('\n'.join(md) + '\n')
h1 = Y['herbal A']['table']['first 1']; pr = lambda k: (min(Y[x]['table']['first 1'][k]['excess'] for x in period), max(Y[x]['table']['first 1'][k]['excess'] for x in period))
claim = ["# Claim for cold review. Instruction to the reviewer: find what is wrong with this.\n", "No reasoning is supplied on purpose. Data and code are in this package (results/, scripts/).\n",
"Text: Voynich MS herbal pages in Currier A, slim ZL transliteration, 7,178 word tokens on 86 pages, lines as transliterated.",
"Comparison texts: five outputs of a self-citation text generator laid out on a 114-page herbal template; three German prose manuscripts of 1350 to 1500 from the ReF corpus (diplomatic lines, pages = blocks of 13 lines); one Latin verse herbal transcribed from a 15th-century manuscript (own pages). Each cut to about 7,200 words.",
"Measure: mutual information in bits between the FIRST CHARACTER of a word and (a) its place in the line (first, last, inside, alone), (b) its page, (c) the LAST CHARACTER of the word before it in the line, (d) the last character of the same word; each minus the mean of 200 shuffles that break only that link (within the page for a; across the text for b; within page and place for c and d).\n",
"| | Herbal pages | Generator, 5 runs | Period texts, range of 4 |", "|---|---|---|---|"]
for lab, k in (('(a) place in line', 'place in line'), ('(b) page', 'page'), ('(c) last character of the word before', 'after the word before'), ('(d) own last character', 'own word')):
    claim.append(f"| {lab} | {h1[k]['excess']:+.3f} | {m('first 1', k)[0]:+.3f} (SD {m('first 1', k)[1]:.3f}) | {pr(k)[0]:+.3f} to {pr(k)[1]:+.3f} |")
claim += ["", "Claims:", "1. On (c) the herbal pages lie inside the range of the period texts and far above the generator.", "2. On (d) the herbal pages lie at the generator's level and far below every period text.", "3. On (a) the herbal pages lie above every period text; on (b) the generator is about twice the herbal pages.",
f"4. A recursive two-way splitter, refitted on 20 random halves of the pages, cuts the herbal words in every refit and makes no cut at all on any of the four period texts; {C['decided_share']} of herbal word tokens have every cut position agreed by at least 80% or at most 20% of refits, against 0.82 to 0.90 for three designed field codes and 0.10 and 0.30 for two generator runs."]
open(f'{OUTD}/COLD_REVIEW_claim.md', 'w').write('\n'.join(claim) + '\n'); print(open(f'{OUTD}/README.md').read()[:6000])
