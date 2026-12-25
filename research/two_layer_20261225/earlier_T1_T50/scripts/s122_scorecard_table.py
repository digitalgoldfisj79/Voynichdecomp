"""T18: the five-draw scorecard table and the per-draw table, from work/s120_seeds_summary.json (written when the seeds were run) and the herbal A figures re-run in s120.
Usage: python3 -I s122_scorecard_table.py"""
import json, csv, statistics as st
R = json.load(open('work/s120_seeds_summary.json')); D = ('v2', 's1', 's2', 's3', 's4'); J = lambda p: json.load(open(f'work/s120_v2_{p}.json')); lk, gl, od, inv = J('links')['herbal_A'], J('glue')['herbal_A'], J('order')['herbal_A'], J('inventory')['herbal_A']
HA = dict(root=0.77, decided=0.276, join=lk['first 1']['after the word before']['excess'], line=lk['first 1']['place in line']['excess'], page2=lk['first 2']['page']['excess'], own1=lk['first 1']['own word']['excess'], glue=gl['glue'], order_p=od['fw_p_S2'], types=inv['types'], once=inv['once_share_of_types'], top10=inv['top10_share'], adj=inv['adjacent_repeat'])
ROWS = [('root', 'First cut: root score (kept in every fit of every draw)', 'kept always, +0.40 or more', 'LANDS'), ('decided', 'Deeper cuts the same in every half (decided share)', '0.45 or less; too tidy at 0.60 or more', 'MISSES in 4 draws of 5'),
        ('join', 'Join, one glyph unit (bits)', '0.07 to 0.21', 'MISSES: about half'), ('line', 'Place in line, one unit (bits)', '0.05 to 0.15', 'MISSES: about half'), ('page2', 'Page link, two units (bits)', '0.09 to 0.27', 'LANDS'),
        ('own1', 'Own vord, start against end, one unit (bits)', '0.20 or less', 'LANDS'), ('glue', 'Free combination (T6 GLUE)', '0.6 to 1.3', 'LANDS'), ('order_p', 'Pair order (T2), family-wise p', '0.05 or more', 'LANDS'),
        ('types', 'Vord types', 'within 25%', 'MISSES: 40% short'), ('once', 'Share of types seen once', 'within 25%', 'MISSES: 31% short'), ('top10', 'Ten commonest vords, share of text', 'within 25%', 'LANDS'), ('adj', 'Adjacent repeats (not registered)', '', '')]
w = csv.writer(open('out/notation/T18_scorecard.csv', 'w', newline='')); w.writerow(['row', 'herbal A', 'built: mean of five draws', 'SD of five draws', 'draw 1 (seed 20261222)', 'draw 2', 'draw 3', 'draw 4', 'draw 5', 'bare control (no start)', 'registered band', 'outcome'])
w.writerow(['Read-back by the written rule', 'n/a', '6465 of 6465', '', '6465', '6465', '6465', '6465', '6465', '6465 of 6465', '100%', 'LANDS'])
for k, name, band, outc in ROWS:
    v = [R[d][k] for d in D]; w.writerow([name, round(HA[k], 4), round(st.mean(v), 4), round(st.stdev(v), 4)] + [round(x, 4) for x in v] + [round(R['bare'][k], 4), band, outc]); print(f"{name:55s} herbal A {HA[k]:.3f} | built {st.mean(v):.3f} (SD {st.stdev(v):.3f}) | bare {R['bare'][k]:.3f} | {outc}")
for k, name in (('prec', 'Known answer: share of the splitter\'s consensus cuts that are true ticket boundaries'), ('rec', 'Known answer: share of true ticket boundaries found'), ('valb', 'Known answer: share of value boundaries found')):
    v = [R[d][k] for d in D]; w.writerow([name, '', round(st.mean(v), 4), round(st.stdev(v), 4)] + v + [R['bare'][k], '', ''])
