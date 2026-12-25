"""T10 tables: cells by hand, registered contrasts with jackknife SEs, the registered reading, and a size-matched bound for each contrast that differs.
Usage: python3 -I s72_by_hand_tables.py"""
import sys, json, csv, math, os, random, pickle, statistics as st
src = open('scripts/s71_by_hand.py').read().split("\nCELLS = ")[0]; sys.argv = ['s71', '/dev/null', '0']; ns = {'__name__': 'H'}; exec(compile(src, 's71_head', 'exec'), ns)
np, arrays, links, gl, parse, joins = (ns[k] for k in ('np', 'arrays', 'links', 'gl', 'parse', 'joins')); OUTD = 'out/by_hand'; os.makedirs(OUTD, exist_ok=True)
C = {}; [C.update(json.load(open(f'work/s71_part{i}.json'))) for i in (0, 1)]; ORDER = ['hand 1 · herbal A', 'hand 1 · pharma A', 'hand 2 · herbal B', 'hand 2 · balneological', 'hand 3 · herbal B', 'hand 3 · recipes', 'hand 5 · herbal B', 'hand 1 · all A', 'hand 2 · all B', 'hand 3 · all B', 'hand 5 · all B']
val = lambda c, q: C[c]['join_skipped']['join 1'] if q == 'join' else C[c]['links'][q]; se = lambda c, q: C[c]['se_skipped']['join 1'] if q == 'join' else C[c]['se'][q]
with open(f'{OUTD}/T10_cells.csv', 'w', newline='') as fh:
    w = csv.writer(fh); w.writerow(['cell', 'pages', 'vords', 'vords per line', 'join (every space a break)', 'SE', 'join (doubtful joins not counted)', 'SE', 'place bits', 'SE', 'place share', 'SE', 'own vord', 'SE', 'block (two glyphs)', 'SE', 'depth (doubtful joins not counted)', 'SE'])
    for c in ORDER:
        d = C[c]; w.writerow([c, d['info']['pages'], d['info']['vords'], d['info']['vords_per_line'], d['links']['join 1'], d['se']['join 1'], d['join_skipped']['join 1'], d['se_skipped']['join 1'], d['links']['place'], d['se']['place'], d['links']['place share'], d['se']['place share'], d['links']['own 1'], d['se']['own 1'], d['links']['block 2'], d['se']['block 2'], round(d['join_skipped']['depth'], 3), d['se_skipped']['depth']])
        print(f"{c:24s} pages {d['info']['pages']:3d} vords {d['info']['vords']:6d} v/line {d['info']['vords_per_line']:5.2f} | join {d['join_skipped']['join 1']:+.3f} ({d['se_skipped']['join 1']:.3f}) | place bits {d['links']['place']:+.3f} ({d['se']['place']:.3f}) share {100 * d['links']['place share']:.1f}% ({100 * d['se']['place share']:.1f}) | own {d['links']['own 1']:+.3f} | block {d['links']['block 2']:+.3f}")
CON = [('subject inside hand 1', 'hand 1 · herbal A', 'hand 1 · pharma A'), ('subject inside hand 2', 'hand 2 · herbal B', 'hand 2 · balneological'), ('subject inside hand 3', 'hand 3 · herbal B', 'hand 3 · recipes'),
       ('hand inside herbal B', 'hand 2 · herbal B', 'hand 3 · herbal B'), ('hand inside herbal B', 'hand 2 · herbal B', 'hand 5 · herbal B'), ('hand inside herbal B', 'hand 3 · herbal B', 'hand 5 · herbal B')]; rows = []
for kind, a, b in CON:
    for q in ('join', 'place share'):
        d = val(b, q) - val(a, q); s = math.hypot(se(a, q), se(b, q)); rows.append(dict(kind=kind, a=a, b=b, measure=q, a_value=val(a, q), b_value=val(b, q), diff=round(d, 4), se=round(s, 4), ratio=round(d / s, 2), detectable=round(2 * s, 4), differs=abs(d / s) >= 2))
subj = [r for r in rows if r['kind'].startswith('subject')]; hand = [r for r in rows if r['kind'].startswith('hand')]
both = any(all(r['differs'] for r in subj if (r['a'], r['b']) == pair) for pair in {(r['a'], r['b']) for r in subj}); anyS = any(r['differs'] for r in subj); anyH = any(r['differs'] for r in hand)
reading = 'FALSIFIED' if (both and not anyH) else 'SUPPORTED' if (not anyS and anyH) else 'MIXED'
print('=== contrasts (b - a) ==='); [print(f"{r['kind']:22s} {r['a']:24s} -> {r['b']:24s} {r['measure']:11s} {r['diff']:+.4f} (SE {r['se']:.4f}) ratio {r['ratio']:+.2f} | smallest detectable {r['detectable']:.4f} | {'DIFFERS' if r['differs'] else 'Inconclusive at this power'}") for r in rows]; print('REGISTERED READING:', reading)
# size-matched bound for each contrast that differs
PA, hdr = parse('all'); PS, _ = parse('skipped'); rng = random.Random(20270300); bounds = []
def sample_pages(cell, n_target, P):
    fs = C[cell]['folios'][:]; rng.shuffle(fs); out = []; n = 0
    for f in fs:
        out.append(P[f]); n += sum(1 for ln in P[f] for w in ln if not w.startswith('?'))
        if n >= n_target: break
    return out
def sample_lines(cell, n_target, P):
    lines = [ln for f in C[cell]['folios'] for ln in P[f]]; i = rng.randrange(len(lines)); out = []; n = 0
    while n < n_target: ln = lines[i % len(lines)]; out.append(ln); n += sum(1 for w in ln if not w.startswith('?')); i += 1
    return [out[k:k + 13] for k in range(0, len(out), 13)]
for r in [r for r in rows if r['differs']]:
    small, large = (r['a'], r['b']) if C[r['a']]['info']['vords'] < C[r['b']]['info']['vords'] else (r['b'], r['a']); n = C[small]['info']['vords']; per_page = C[large]['info']['vords'] / C[large]['info']['pages']; P = PS if r['measure'] == 'join' else PA; vals = []
    for k in range(300):
        pg = sample_pages(large, n, P) if n >= 3 * per_page else sample_lines(large, n, P); D = arrays(pg, gl)
        vals.append(joins(D, 20270400 + k, 60)['join 1'] if r['measure'] == 'join' else links(D, 20270400 + k, B=60)['place share']['excess'])
    vals.sort(); lo, hi = vals[7], vals[292]; v = val(small, r['measure']); b = dict(contrast=f"{r['a']} -> {r['b']}", measure=r['measure'], small=small, small_value=v, large=large, sample_vords=n, by='pages' if n >= 3 * per_page else 'runs of lines', mean=round(st.mean(vals), 4), sd=round(st.stdev(vals), 4), lo95=round(lo, 4), hi95=round(hi, 4), survives=not (lo <= v <= hi)); bounds.append(b); print('BOUND', json.dumps(b), flush=True)
with open(f'{OUTD}/T10_contrasts.csv', 'w', newline='') as fh:
    w = csv.writer(fh); w.writerow(list(rows[0].keys())); [w.writerow(list(r.values())) for r in rows]
with open(f'{OUTD}/T10_size_matched_bound.csv', 'w', newline='') as fh:
    w = csv.writer(fh)
    if bounds: w.writerow(list(bounds[0].keys())); [w.writerow(list(b.values())) for b in bounds]
pickle.dump(dict(cells=C, contrasts=rows, reading=reading, bounds=bounds), open('work/T10_results.pkl', 'wb')); json.dump(dict(contrasts=rows, reading=reading, bounds=bounds), open('work/s72_summary.json', 'w'), indent=1)
