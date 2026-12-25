"""T25 summary: Notation Four beside herbal A, Notation Two and Notation Three.   Usage: python3 -I s145_four_summary.py"""
import json, csv, os, pickle, re, random, collections, statistics as st
def row(tag, pre='T25'):
    J = lambda p: json.load(open(f'work/s120_{tag}_{p}.json')); lk, inv, cs, gl, od = J('links'), J('inventory'), J('consensus'), J('glue'), J('order'); t = lk['built']
    d = dict(root=cs['root_score_mean'], decided=cs['decided_share'], join=t['first 1']['after the word before']['excess'], line=t['first 1']['place in line']['excess'], page2=t['first 2']['page']['excess'], own1=t['first 1']['own word']['excess'], glue=gl['built']['glue'], order_p=od['built']['fw_p_S2'], types=inv['built']['types'], once=inv['built']['once_share_of_types'], top10=inv['built']['top10_share'], page1=t['first 1']['page']['excess'], line_last=t['last 1']['place in line']['excess'], adj=inv['built']['adjacent_repeat'], tokens=inv['built']['tokens'], length=inv['built']['mean_units'], kept=cs['root_kept'])
    p = f'work/{pre}_build_{tag}_eval.json'
    if os.path.exists(p): e = json.load(open(p)); d.update(sheet_first=e['sheet_first'][0], sheet_last=e['sheet_last'][0], two=e['shared'] + e['own'], bits_vord=e['bits'][0], bits_says=e['bits'][1], readback=e['readback'][0] / e['readback'][1])
    return d
h = json.load(open('work/s120_late3_0_links.json'))['herbal_A']; hi = json.load(open('work/s120_late3_0_inventory.json'))['herbal_A']; rep = json.load(open('work/s140_replication.json'))
HA = dict(root=0.77, decided=0.276, join=h['first 1']['after the word before']['excess'], line=h['first 1']['place in line']['excess'], page2=h['first 2']['page']['excess'], own1=h['first 1']['own word']['excess'], glue=0.955, order_p=0.192, types=hi['types'], once=hi['once_share_of_types'], top10=hi['top10_share'], page1=h['first 1']['page']['excess'], line_last=h['last 1']['place in line']['excess'], adj=hi['adjacent_repeat'], tokens=hi['tokens'], length=hi['mean_units'], sheet_first=rep['(a) herbal A, ZL, first glyph']['same_sheet']['effect'], sheet_last=rep['(a) herbal A, ZL, last glyph']['same_sheet']['effect'], two=0.073)
SETS = {'Two: one ticket, sheet habit': [f'n2flow_{i}' for i in range(5)], 'Three: free fusing + row ends': [f'n3ends_{i}' for i in range(5)], 'Four A: one ticket (control)': [f'n4one_{i}' for i in range(5)], 'Four B: several tickets': [f'n4many_{i}' for i in range(5)], 'Four C: several tickets, one source per sheet': [f'n4src_{i}' for i in range(5)], 'Four D: a ticket for each place in the row': [f'n4place_{i}' for i in range(5)]}
band = dict(root=(0.4, 9), decided=(0, 0.45), join=(0.07, 0.21), line=(0.05, 0.15), page2=(0.09, 0.27), own1=(0, 0.20), glue=(0.6, 1.3), order_p=(0.05, 1), types=(1589.25, 2648.75), once=(0.517, 0.861), top10=(0.1478, 0.2463)); out = {'herbal A': HA}
NM = dict(root='First cut: root score', decided='Deeper cuts the same in every half', join='Join, one glyph unit (bits)', line='Place in line, first glyph (bits)', page2='Page link, two units (bits)', own1='Own vord, start against end (bits)', glue='Free combination (GLUE)', order_p='Pair order, family-wise p', types='Vord types', once='Share of types seen once', top10='Ten commonest vords, share', page1='Not registered: page link, first glyph (bits)', line_last='Not registered: place in line, last glyph (bits)', sheet_first='Not registered: sheet likeness, first glyph', sheet_last='Not registered: sheet likeness, last glyph', adj='Not registered: adjacent repeats', two='Not registered: two tickets in one vord, share', length='Not registered: mean length, glyph units', tokens='Vords in the text', bits_vord='Bits per vord as written', bits_says='Bits per vord of what it says')
for n, tags in SETS.items(): R = [row(t, 'T25') for t in tags]; out[n] = {k: (round(st.mean(r[k] for r in R), 4), round(st.stdev(r[k] for r in R), 4), [r[k] for r in R]) for k in NM if k in R[0]}; out[n]['readback'] = [r.get('readback') for r in R]; out[n]['kept'] = [r['kept'] for r in R]; out[n]['rows_in_by_draw'] = [sum(band[k][0] <= r[k] <= band[k][1] for k in band) + 1 for r in R]
os.makedirs('out/notation_four', exist_ok=True); w = csv.writer(open('out/notation_four/T25_scorecard.csv', 'w', newline='')); w.writerow(['row', 'registered band', 'herbal A'] + [f'{n}: {x}' for n in SETS for x in ('mean', 'SD')])
for k in NM:
    w.writerow([NM[k], '' if k not in band else f'{band[k][0]} to {band[k][1]}', round(HA[k], 4) if k in HA else ''] + [x for n in SETS for x in (out[n][k][:2] if k in out[n] else ('', ''))])
    print(f"{k:11s} HA {HA.get(k, float('nan')):9.3f} | " + ' | '.join((f"{out[n][k][0]:.3f} ({out[n][k][1]:.3f})" + ('' if k not in band else ' in' if band[k][0] <= out[n][k][0] <= band[k][1] else ' OUT')) if k in out[n] else '      -      ' for n in SETS))
print('order p by draw', {n: [round(x, 3) for x in out[n]['order_p'][2]] for n in SETS}); print('read-back', {n: out[n]['readback'] for n in SETS}); print('rows landed of 12 (read-back counted), on the means', {n: 1 + sum(band[k][0] <= out[n][k][0] <= band[k][1] for k in band) for n in SETS}); print('rows landed by draw', {n: out[n]['rows_in_by_draw'] for n in SETS})
# herbal A cut to the built text's size (pages dropped at random): types and one-off share
import importlib.util, sys
sys.argv = ['x', 'none', '/dev/null', '400']; spec = importlib.util.spec_from_file_location('L', 'scripts/s26_order_ladder.py'); L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L); S = L.slim()['pages']; hA = L.sections()['herbal A']; pages = []
for f, Ls in S.items():
    if hA(f):
        ws = [w for r in Ls.values() for w in re.split(r'[ .]+', ((r.get('s') or {}).get('ZLZB') or (r.get('t') or {}).get('ZLZB') or '')) if re.fullmatch(r'[a-z]+', w)]
        if ws: pages.append(ws)
rg = random.Random(5); cut = {}
for n, key in (('Four B: several tickets', 'B'), ('Four D: a ticket for each place in the row', 'D')):
    N_ = round(out[n]['tokens'][0]); ty, on = [], []
    for _ in range(200):
        idx = list(range(len(pages))); rg.shuffle(idx); t = []
        for i in idx:
            if len(t) >= N_: break
            t += pages[i]
        c = collections.Counter(t[:N_]); ty.append(len(c)); on.append(sum(v == 1 for v in c.values()) / len(c))
    cut[n] = dict(vords=N_, types=(round(st.mean(ty)), round(st.stdev(ty))), once=(round(st.mean(on), 3), round(st.stdev(on), 3))); print('herbal A cut to', N_, 'vords: types %d (SD %d), one-off share %.3f (SD %.3f)' % (cut[n]['types'] + cut[n]['once']), '| built', out[n]['types'][:2], out[n]['once'][:2])
out['herbal A cut to size'] = cut; json.dump(out, open('work/s145_four_summary.json', 'w'), indent=1)
