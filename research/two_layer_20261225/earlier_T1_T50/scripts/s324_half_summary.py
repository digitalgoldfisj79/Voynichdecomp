"""T41 summary: V9 with counts from one half of the language B herbal pages, scored on the other half; the real other half on the same card as a ceiling.   Usage: python3 -I s324_half_summary.py"""
import json, csv, os, pickle, statistics as st
os.chdir('/home/claude'); J = lambda tag, p: json.load(open(f'work/s120_{tag}_{p}.json'))
def stats(tag, real=False):
    lk, inv, cs, gl, od = (J(tag, p) for p in ('links', 'inventory', 'consensus', 'glue', 'order')); t = lk['built']; nr = json.load(open(f'work/T41/rows_{tag}.json'))[tag]
    jn = (J(tag + 'tak', 'links')['built'] if real else t)['first 1']['after the word before']['excess']
    return dict(root=cs['root_score_mean'], decided=cs['decided_share'], join=jn, line=t['first 1']['place in line']['excess'], page2=t['first 2']['page']['excess'], own1=t['first 1']['own word']['excess'], glue=gl['built']['glue'], order_p=od['built']['fw_p_S2'], types=inv['built']['types'], once=inv['built']['once_share_of_types'], top10=inv['built']['top10_share'],
                readback=1.0 if real else (lambda r: r[0] / r[1])(pickle.load(open(f'work/T41/build_{tag}.pkl', 'rb'))['readback']), echo=nr['echo'], page_kind=nr['page_kind'], page_ending=nr['page_ending'], tokens=inv['built']['tokens'], length=inv['built']['mean_units'], line_last=t['last 1']['place in line']['excess'], page1=t['first 1']['page']['excess'], page_kind_sheet=nr['page_kind_over_sheet'], page_ending_sheet=nr['page_ending_over_sheet'])
NM = dict(join='Join, bits', line='Place in line, first glyph, bits', echo='Echo of the kind, share', page_ending='Page shifts the ending, bits', page_kind='Page shifts the kind, bits', top10='Ten commonest, share', types='Vord types', once='One-off share', own1='Own vord, start against end, bits', page2='Page link, two units, bits', glue='Free combination (GLUE)', order_p='Pair order p', root='First cut, root score', decided='Deeper cuts settled', readback='Read-back',
          line_last='OFF CARD: place in line, last glyph, bits', page1='OFF CARD: page link, first glyph, bits', length='OFF CARD: mean length, glyphs', tokens='OFF CARD: vords', page_kind_sheet='OFF CARD: page over sheet, kind', page_ending_sheet='OFF CARD: page over sheet, ending')
OUT = {}
PFX = os.environ.get('PFX', 'h'); NAME = os.environ.get('NAME', 'V9')
for H, T, O in (('B', PFX + 'ab', 'A'), ('A', PFX + 'ba', 'B')):
    HB = stats(f'realh{H}', True); CE = stats(f'realh{O}', True); half = lambda k: (.5 * HB[k], 1.5 * HB[k]); qu = lambda k: (.75 * HB[k], 1.25 * HB[k])
    band = dict(root=(0.4, 9), decided=(0, 0.45), join=half('join'), line=half('line'), page2=half('page2'), own1=(0, 0.20), glue=(0.6, 1.3), order_p=(0.05, 1), types=qu('types'), once=qu('once'), top10=qu('top10'), readback=(1.0, 1.0), echo=(-9, 0.10), page_kind=half('page_kind'), page_ending=half('page_ending'))
    R = [stats(f'{T}_{i}') for i in range(5)]; M = {k: st.mean(r[k] for r in R) for k in NM}; SD = {k: st.stdev(r[k] for r in R) for k in NM}; inb = lambda d, k: band[k][0] <= d[k] <= band[k][1]
    res = dict(target=HB, ceiling=CE, mean=M, sd=SD, band=band, rows_mean=sum(inb(M, k) for k in band), rows_by_draw=[sum(inb(r, k) for k in band) for r in R], rows_ceiling=sum(inb(CE, k) for k in band), out_mean=[k for k in band if not inb(M, k)], out_ceiling=[k for k in band if not inb(CE, k)], draws=R); OUT[H] = res
    w = csv.writer(open(f'out/half_check/1_{NAME}_scored_on_half_{H}.csv', 'w', newline='')); w.writerow(['row', f'half {H} (scored)', 'band', f'{NAME}, counts from half {O}: mean of 5', 'SD of draws', 'build over manuscript', 'in band', f'real half {O} on the same card', 'real over real', 'in band'])
    print(f'\n=== scored on half {H} (counts from half {O}) ===   rows of 15: {NAME} mean {res["rows_mean"]} by draw {res["rows_by_draw"]} | real half {O}: {res["rows_ceiling"]}   out: {NAME} {res["out_mean"]} | real {res["out_ceiling"]}')
    for k in NM:
        b = band.get(k); rat = M[k] / HB[k] if abs(HB[k]) > 1e-9 else float('nan'); rc = CE[k] / HB[k] if abs(HB[k]) > 1e-9 else float('nan')
        w.writerow([NM[k], round(HB[k], 4), f'{round(b[0], 4)} to {round(b[1], 4)}' if b else '', round(M[k], 4), round(SD[k], 4), round(rat, 3), ('in' if inb(M, k) else 'OUT') if b else '', round(CE[k], 4), round(rc, 3), ('in' if inb(CE, k) else 'OUT') if b else ''])
        print(f"{NM[k][:44]:44s} half {H} {HB[k]:9.3f} | {NAME} {M[k]:9.3f} ({SD[k]:.3f}) x{rat:5.2f} {('in ' if inb(M, k) else 'OUT') if b else '   '} | real {O} {CE[k]:9.3f} x{rc:5.2f} {('in ' if inb(CE, k) else 'OUT') if b else ''}")
json.dump(OUT, open(f'work/T41/summary_{NAME}.json', 'w'), indent=1, default=float)
