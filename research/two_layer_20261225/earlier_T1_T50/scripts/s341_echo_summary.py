"""T43 summary: T38's echo measure on period texts (opening against last two letters), each with its own shuffle, beside the manuscript under both cuts.   Usage: python3 -I s341_echo_summary.py"""
import json, csv, statistics as st, collections, os
os.chdir('/home/claude'); R = {}
for f in ('ms', 'herb0', 'herb1', 'ctx0', 'ctx1', 'dev', 'held', 'known'):
    if os.path.exists(f'work/T43/{f}.json'): R.update(json.load(open(f'work/T43/{f}.json')))
rows = []; by = collections.defaultdict(lambda: dict(w=[], s=[], sd=[], f1=[]))
for k, v in R.items():
    a = v.get('c3l2') or v.get('kind'); rows.append([k, v.get('group'), v.get('lang', ''), v.get('order', ''), round(a['local'], 3), round(a['local_sd'], 3), round(a['near'], 3), round(a['sheet'], 3), a['n'], a['grouped'], round(v['f1l2']['local'], 3) if 'f1l2' in v else ''])
    if 'text' in v:
        t = by[(v['group'], v['text'], v['lang'])]; (t['s'] if v['order'] == 'shuffled' else t['w']).append(a['local']); t['sd'].append(a['local_sd'])
        if 'f1l2' in v: t['f1'].append(v['f1l2']['local'])
os.makedirs('out/echo_texts', exist_ok=True); w = csv.writer(open('out/echo_texts/1_every_run.csv', 'w', newline='')); w.writerow(['corpus and chunk', 'group', 'language', 'order', 'LOCAL share (three classes of opening against last two units; manuscript T38 rows: kind against ending)', 'null SD', 'near', 'sheet', 'words read', 'with a same-ending neighbour within 3 lines', 'LOCAL with the first unit itself']); w.writerows(rows)
T = [(g, t, lg, st.mean(d['w']), st.mean(d['s']), len(d['w']), st.mean(d['sd']), (st.stdev(d['w']) if len(d['w']) > 1 else float('nan'))) for (g, t, lg), d in by.items()]
w = csv.writer(open('out/echo_texts/2_by_text.csv', 'w', newline='')); w.writerow(['text', 'group', 'language', 'chunks', 'LOCAL as written (mean of chunks)', 'SD across chunks', 'LOCAL shuffled (mean)', 'as written less shuffled', 'mean null SD of one chunk'])
for g, t, lg, a, s, n, sd, sc in sorted(T, key=lambda x: (x[0], -x[3])): w.writerow([t, g, lg, n, round(a, 3), round(sc, 3) if sc == sc else '', round(s, 3), round(a - s, 3), round(sd, 3)])
SUM = {}
for grp in sorted({x[0] for x in T}):
    x = [y for y in T if y[0] == grp]; a = [y[3] for y in x]; s = [y[4] for y in x]; d = [y[3] - y[4] for y in x]
    SUM[grp] = dict(texts=len(x), median_written=st.median(a), min=min(a), max=max(a), median_shuffled=st.median(s), median_diff=st.median(d), at_least_010=sum(v >= 0.10 for v in a), at_most_005=sum(v <= 0.05 for v in a), above_ms_upper=sum(v > 0.059 for v in a))
    print(f"{grp:44s} texts {len(x):2d} | as written: median {st.median(a):+.3f} (min {min(a):+.3f}, max {max(a):+.3f}) | shuffled median {st.median(s):+.3f} | written less shuffled median {st.median(d):+.3f} | at least 0.10: {SUM[grp]['at_least_010']}; at most 0.05: {SUM[grp]['at_most_005']}; above 0.059: {SUM[grp]['above_ms_upper']}")
for g, t, lg, a, s, n, sd, sc in sorted(T, key=lambda x: -x[3]):
    if g == 'period herbal or medical': print(f"   {t[:40]:40s} {lg:7s} chunks {n} | as written {a:+.3f} (SD across chunks {sc:.3f}) | shuffled {s:+.3f} | difference {a - s:+.3f}")
allc = [v['c3l2']['local'] for v in R.values() if v.get('order') == 'shuffled' and 'c3l2' in v and 'text' in v]; print(f"all shuffled chunks (texts): n {len(allc)} mean {st.mean(allc):+.3f} SD {st.stdev(allc):.3f} max {max(allc):+.3f}"); SUM['shuffled_chunks'] = dict(n=len(allc), mean=st.mean(allc), sd=st.stdev(allc), max=max(allc))
for k, v in R.items():
    if v.get('group') == 'manuscript': a = v.get('c3l2') or v.get('kind'); print(f"   {k:58s} {a['local']:+.3f} (SD {a['local_sd']:.3f})")
json.dump(SUM, open('work/T43/summary.json', 'w'), indent=1)
