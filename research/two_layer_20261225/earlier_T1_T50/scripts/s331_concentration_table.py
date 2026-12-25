"""T42 tables and figure.  Reads work/T42/local.json (s330) and work/T42/server.json (figures returned by the SQL in out/concentration/4_supabase_query.sql).   Usage: python3 -I s331_concentration_table.py"""
import json, csv, statistics as st, collections, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
L = json.load(open('/home/claude/work/T42/local.json')); S = json.load(open('/home/claude/work/T42/server.json')); TG = L['target']; KEYS = ('t1', 't3', 't10', 't30'); O = '/home/claude/out/concentration/'
D = lambda p, t=TG: sum(abs(p[k] - t[k]) for k in KEYS) / 4
MW = {k: (L['manuscript']['A']['r']['W'][k] + L['manuscript']['B']['r']['W'][k]) / 2 for k in KEYS}   # whole-vord profile: a second target, added after the run, descriptive
rows = []; RD = ('W', 'C', 'TAG', 'L1', 'L2', 'L3')
def add(name, group, lang, n, r, struck=None):
    for rd in RD:
        if rd in r: p = r[rd]; rows.append([name, group, lang, n, rd, p['windows']] + [round(p[k], 4) for k in KEYS] + [round(x, 4) if x == x else '' for x in p['sd']] + [round(p['bits'], 2), round(D(p), 3), round(D(p, MW), 3), round(struck, 3) if (struck is not None and rd == 'C') else ''])
for k, v in L['texts'].items(): add(k, v['group'], v['lang'], v['n'], v['r'], v.get('struck_share'))
for t, r in S['stats'].items(): m = S['meta'][t]; add(m[0], 'herbal text in Supabase' + (' (diplomatic, early print)' if t in ('silvatico', 'simon') else ' (edition; not period-appropriate as text)'), m[1], m[2], r, m[3])
w = csv.writer(open(O + '1_every_text_and_reading.csv', 'w', newline='')); w.writerow(['text', 'group', 'language', 'words', 'reading (W whole words; C function words struck; TAG the 104 tags; L1 L2 L3 last letters)', 'windows of 1,500', 'commonest', 'three commonest', 'ten commonest', 'thirty commonest', 'SD commonest', 'SD three', 'SD ten', 'SD thirty', 'bits', 'D to the manuscript endings', 'D to the manuscript whole vords (added after the run)', 'share of words struck']); w.writerows(rows)
w = csv.writer(open(O + '2_manuscript.csv', 'w', newline='')); w.writerow(['half', 'vords', 'reading', 'commonest', 'three commonest', 'ten commonest', 'thirty commonest', 'bits', 'D to the target (mean of the two halves by the ending rule)'])
for h in ('A', 'B'):
    for rd, p in L['manuscript'][h]['r'].items(): w.writerow([h, L['manuscript'][h]['n'], {'W': 'whole vords', 'END': 'ending by the T38 rule', 'L1': 'last glyph', 'L2': 'last two glyphs', 'L3': 'last three glyphs'}[rd]] + [round(p[k], 4) for k in KEYS] + [round(p['bits'], 2), round(p['D'], 3)])
SJ = json.load(open('/home/claude/work/T42/stop.json')); json.dump(dict(Latin=SJ['Latin'], German=SJ['German'], supabase=S['stop']), open(O + '3_function_words_struck.json', 'w'), ensure_ascii=False, indent=1)
per = [r for r in rows if r[1].startswith('period herbal')]; SUM = {}
for grp, sel in (('period herbal or medical (9 texts)', per), ('herbal texts in Supabase (7)', [r for r in rows if r[1].startswith('herbal text in Supabase')]), ('period, not a herbal: German', [r for r in rows if r[1] == 'period, not a herbal' and r[2] == 'German']), ('period, not a herbal: Dutch', [r for r in rows if r[1] == 'period, not a herbal' and r[2] == 'Dutch'])):
    for rd in RD:
        x = [r for r in sel if r[4] == rd]
        if x: SUM[f'{grp} | {rd}'] = dict(n=len(x), D_min=min(r[15] for r in x), D_median=st.median(r[15] for r in x), D_max=max(r[15] for r in x), within=sum(r[15] <= 0.05 for r in x), profile=[round(st.mean(r[6 + i] for r in x), 3) for i in range(4)], Dw_median=st.median(r[16] for r in x), Dw_within=sum(r[16] <= 0.05 for r in x), bits=round(st.mean(r[14] for r in x), 2))
w = csv.writer(open(O + '0_summary.csv', 'w', newline='')); w.writerow(['group', 'reading', 'texts', 'mean share: commonest', 'three', 'ten', 'thirty', 'mean bits', 'D to manuscript endings: min', 'median', 'max', 'texts within 0.05', 'D to manuscript whole vords: median', 'texts within 0.05'])
for k, v in SUM.items(): g, rd = k.split(' | '); w.writerow([g, rd, v['n']] + v['profile'] + [v['bits'], round(v['D_min'], 3), round(v['D_median'], 3), round(v['D_max'], 3), v['within'], round(v['Dw_median'], 3), v['Dw_within']]); print(f"{k:46s} n={v['n']:3d} {v['profile']} bits {v['bits']:5.2f} | D {v['D_min']:.3f} / {v['D_median']:.3f} / {v['D_max']:.3f} within {v['within']:3d} | to whole vords {v['Dw_median']:.3f} within {v['Dw_within']}")
json.dump(dict(summary=SUM, target_endings=TG, target_whole_vords=MW), open('/home/claude/work/T42/summary.json', 'w'), indent=1)
fig, ax = plt.subplots(figsize=(8.8, 5.2), dpi=140); X = [0, 1, 2, 3]; lab = ['commonest', 'three\ncommonest', 'ten\ncommonest', 'thirty\ncommonest']
ser = [('W', 'whole words', '#2F6F8F', 0.02), ('C', 'content words (function words struck)', '#B4532A', 0), ('TAG', 'the 104 properties (tagged words only)', '#7A5BA6', 0.015), ('L2', 'last two letters of each word', '#2F7D5B', -0.015)]
for rd, nm, c, dy in ser:
    x = [r for r in per if r[4] == rd]; m = [st.mean(r[6 + i] for r in x) for i in range(4)]; lo = [min(r[6 + i] for r in x) for i in range(4)]; hi = [max(r[6 + i] for r in x) for i in range(4)]
    ax.fill_between(X, lo, hi, color=c, alpha=0.15, lw=0); ax.plot(X, m, '-o', color=c, lw=2, ms=5, label=f'{nm} ({len(x)} texts)'); ax.text(3.06, m[3] + dy, nm.split(' (')[0], color=c, fontsize=8, va='center')
ax.plot(X, [TG[k] for k in KEYS], '-s', color='#111111', lw=2.6, ms=7, label="MANUSCRIPT: vord endings (mean of the two halves)"); ax.text(3.06, TG['t30'] + 0.03, 'manuscript endings', color='#111111', fontsize=8, va='center', fontweight='bold')
ax.plot(X, [MW[k] for k in KEYS], '--s', color='#666666', lw=1.6, ms=5, label='manuscript: whole vords'); ax.text(3.06, MW['t30'] - 0.025, 'manuscript whole vords', color='#666666', fontsize=8, va='center')
ax.set_xticks(X); ax.set_xticklabels(lab, fontsize=9); ax.set_xlim(-0.2, 4.3); ax.set_ylim(0, 1); ax.set_ylabel('share of running items in a window of 1,500', fontsize=9)
for s in ('top', 'right'): ax.spines[s].set_visible(False)
ax.legend(fontsize=8, frameon=False, loc='upper left'); fig.suptitle('Period herbals read four ways, against the manuscript (lines: mean; shading: range across texts)', fontsize=10.5, x=0.02, ha='left'); fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(O + 'concentration.png')
