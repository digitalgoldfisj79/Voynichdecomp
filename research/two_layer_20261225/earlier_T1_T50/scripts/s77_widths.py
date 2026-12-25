"""T13: measured space widths (Voynich Stats space atlas) by contact.  One instrument for Phase 1 (known answers) and Phase 2 (the B contacts).
compare(c, m): c = breaks under test, m = comparison breaks.  D = median width(m) - median width(c) in character widths; tail = share of breaks
narrower than the page scribe's own tenth-percentile width; SEs from resampling pages (both sets together).
Reading: NARROW if (D >= 0.15 and D >= 3 SE) or (tail_c >= 2 x tail_m and tail difference >= 3 SE); WIDER if D <= -0.15 and D <= -3 SE;
ORDINARY if |D| + 2 SE < 0.15 and tail_c < 1.5 x tail_m; otherwise INCONCLUSIVE.
Usage: python3 -I s77_widths.py phase1|phase2 OUTJSON"""
import sys, re, json, pickle, collections, difflib
import numpy as np
MODE, OUT = sys.argv[1], sys.argv[2]
P = pickle.load(open('work/s76_breaks.pkl', 'rb')); rows, inner, SCR = P['rows'], P['inner'], P['scribes']
UNIT = re.compile(r'c[ktpf]h|ch|sh|[a-z]'); gl = lambda w: UNIT.findall(w)
# ---- break marks from ZL3b on disk (plain '.', doubtful ','), by lining the site line up with the ZL3b line
Z = 'ext2/voynich-units/voynich_decipherment_repro_bundle/voynich_calibration_sources/ZL3b.txt'; LOC = re.compile(r'^<(f\w+?)\.(\w+),(.)(\w+)>\s*(.*)$'); zl = {}
def clean(body):
    body = re.sub(r'<![^>]*>', '', body).replace('<%>', '').replace('<$>', ''); body = re.sub(r'\[([^:\]]*):[^\]]*\]', r'\1', body); body = re.sub(r'\{([^}]*)\}', r'\1', body)
    body = re.sub(r'@\d+;', '?', body).replace('!', '').replace("'", ''); return re.sub(r'<[^>]*>', '.', body).strip().strip('.,')
for raw in open(Z, encoding='utf-8', errors='replace'):
    m = LOC.match(raw.rstrip('\n'))
    if m:
        parts = re.split(r'([.,]+)', clean(m.group(5))); zl[(m.group(1), m.group(2))] = (parts[0::2], [2 if ',' in s else 1 for s in parts[1::2]])
byline = collections.defaultdict(list)
for r in rows: byline[(r['f'], r['ln'])].append(r)
src = collections.Counter()
for (f, ln), rs in byline.items():
    rs.sort(key=lambda r: r['i']); sw = [rs[0]['L']] + [r['R'] for r in rs]; z = zl.get((f, str(ln)))
    for r in rs: r['zmark'] = 0
    if not z: continue
    zw, zs = z
    for a, b, n in difflib.SequenceMatcher(None, sw, zw, autojunk=False).get_matching_blocks():
        for k in range(n - 1): rs[a + k]['zmark'] = zs[b + k]
for r in rows: src[(r['mark'], r['zmark'])] += 1
P10 = {k: v['width100']['p10'] / 100 for k, v in SCR.items()}
def val(r): return r['w'] if r['kind'] in (0, 1) else 0.0 if r['kind'] == 2 else 5.5
for r in rows:
    r['v'] = val(r) if r['kind'] < 4 else None; r['lg'] = (gl(r['L']) or ['?'])[-1]; r['fg'] = (gl(r['R']) or ['?'])[0]
    r['tight'] = None if r['v'] is None else int(r['v'] < P10.get(r['atlas_scribe'] or 'all', P10['all']))
ok = [r for r in rows if r['v'] is not None and 'P' in r['u'] and re.fullmatch(r'[a-z]+', r['L']) and re.fullmatch(r'[a-z]+', r['R'])]
CELL = {'B, hands 2 and 3': lambda r: r['Lang'] == 'B' and r['H'] in ('2', '3'), 'B, hand 2': lambda r: r['Lang'] == 'B' and r['H'] == '2', 'B, hand 3': lambda r: r['Lang'] == 'B' and r['H'] == '3', 'A, hand 1': lambda r: r['Lang'] == 'A' and r['H'] == '1'}
def compare(c, m, seed=0, B=1000):
    """c, m: lists of break rows.  Returns the statistics and the reading."""
    rng = np.random.default_rng(seed); pages = sorted({r['f'] for r in c} | {r['f'] for r in m}); pi = {f: i for i, f in enumerate(pages)}
    def arr(rs): return np.array([pi[r['f']] for r in rs]), np.array([r['v'] for r in rs]), np.array([r['tight'] for r in rs], float)
    cp, cv, ct = arr(c); mp, mv, mt = arr(m); D = float(np.median(mv) - np.median(cv)); Tc, Tm = float(ct.mean()), float(mt.mean())
    ci = [np.where(cp == i)[0] for i in range(len(pages))]; mi = [np.where(mp == i)[0] for i in range(len(pages))]; ds, ts = [], []
    for _ in range(B):
        pick = rng.integers(0, len(pages), len(pages)); a = np.concatenate([ci[i] for i in pick]); b = np.concatenate([mi[i] for i in pick])
        if len(a) < 5 or len(b) < 5: continue
        ds.append(np.median(mv[b]) - np.median(cv[a])); ts.append(ct[a].mean() - mt[b].mean())
    seD, seT = float(np.std(ds)), float(np.std(ts)); ratio = Tc / Tm if Tm > 0 else float('inf')
    med_route = D >= 0.15 and D >= 3 * seD; tail_route = ratio >= 2 and (Tc - Tm) >= 3 * seT
    wide = D <= -0.15 and D <= -3 * seD
    read = 'NARROW' if (med_route or tail_route) else 'WIDER' if wide else 'ORDINARY' if (abs(D) + 2 * seD < 0.15 and ratio < 1.5) else 'INCONCLUSIVE'
    pc = [r['pct'] for r in c if r['kind'] == 0]; pm = [r['pct'] for r in m if r['kind'] == 0]
    return dict(n_c=len(c), n_m=len(m), pages=len(pages), median_c=round(float(np.median(cv)), 3), median_m=round(float(np.median(mv)), 3), D=round(D, 3), se_D=round(seD, 3), D_over_se=round(D / seD, 1) if seD else None,
                tail_c=round(Tc, 4), tail_m=round(Tm, 4), tail_ratio=round(ratio, 2), tail_diff=round(Tc - Tm, 4), se_tail=round(seT, 4), tail_over_se=round((Tc - Tm) / seT, 1) if seT else None,
                median_pct_c=float(np.median(pc)) if pc else None, median_pct_m=float(np.median(pm)) if pm else None, in_one_box_or_touching_c=round(sum(r['kind'] in (1, 2) for r in c) / len(c), 4),
                in_one_box_or_touching_m=round(sum(r['kind'] in (1, 2) for r in m) / len(m), 4), route=('median' if med_route else '') + ('+tail' if tail_route else ''), reading=read)
def show(name, r): print(f"  {name:58s} n {r['n_c']:5d} vs {r['n_m']:5d} | median {r['median_c']:.2f} vs {r['median_m']:.2f}  D {r['D']:+.3f} (SE {r['se_D']:.3f}, {r['D_over_se']}) | tail {100 * r['tail_c']:.1f}% vs {100 * r['tail_m']:.1f}% (x{r['tail_ratio']}, {r['tail_over_se']} SE) | {r['reading']} {r['route']}")
res = {'mark_sources (file mark, ZL3b-on-disk mark)': {str(k): v for k, v in sorted(src.items())}}

if MODE == 'phase1':
    # ---------------- known answers only; no contact-specific width is read here
    inn = np.array([x['w'] for x in inner]); res['inside-word gaps (measured only)'] = dict(n=len(inn), p10=float(np.quantile(inn, .1)), median=float(np.median(inn)), p90=float(np.quantile(inn, .9)))
    print('inside-word gaps measured:', res['inside-word gaps (measured only)'])
    for cell in ('B, hands 2 and 3', 'A, hand 1'):
        S = [r for r in ok if CELL[cell](r)]; plain = [r for r in S if r['zmark'] == 1]; unc = [r for r in S if r['zmark'] == 2]; pages = sorted({r['f'] for r in S}); odd = set(pages[1::2])
        print(cell, 'breaks', len(S), 'plain', len(plain), 'doubtful', len(unc), 'unknown', len(S) - len(plain) - len(unc), '| all-break median', round(float(np.median([r['v'] for r in S])), 3))
        k = ('DEV ' if cell.startswith('B') else 'HELD-OUT ') + cell
        res[k + ' | positive: doubtful against plain'] = compare(unc, plain, 1); show(k + ' positive: doubtful vs plain', res[k + ' | positive: doubtful against plain'])
        res[k + ' | mirrored positive: plain against doubtful'] = compare(plain, unc, 6); show(k + ' mirrored positive: plain vs doubtful', res[k + ' | mirrored positive: plain against doubtful'])
        res[k + ' | negative: plain, odd pages against even pages'] = compare([r for r in plain if r['f'] in odd], [r for r in plain if r['f'] not in odd], 2); show(k + ' negative: plain odd vs even pages', res[k + ' | negative: plain, odd pages against even pages'])
        rng = np.random.default_rng(5); idx = rng.permutation(len(plain)); h = len(plain) // 10
        res[k + ' | negative: a random tenth of plain against the rest'] = compare([plain[i] for i in idx[:h]], [plain[i] for i in idx[h:]], 3); show(k + ' negative: random tenth vs rest', res[k + ' | negative: a random tenth of plain against the rest'])
    S = [r for r in ok if CELL['B, hands 2 and 3'](r) and r['zmark'] == 1]
    res['HELD-OUT | negative: hand 2 plain against hand 3 plain'] = compare([r for r in S if r['H'] == '2'], [r for r in S if r['H'] == '3'], 4); show('HELD-OUT negative: hand 2 plain vs hand 3 plain', res['HELD-OUT | negative: hand 2 plain against hand 3 plain'])
    # ---------------- calibration: plant inside-word-like gaps into random plain breaks (n = 700 and n = 200), 200 draws each
    rng = np.random.default_rng(11); pv = np.array([r['v'] for r in S]); p10 = np.array([P10.get(r['atlas_scribe'] or 'all', P10['all']) for r in S]); cal = {}
    for n in (700, 200):
        for f in (0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5):
            Ds, Rs, fire = [], [], 0
            for _ in range(200):
                i = rng.integers(0, len(pv), n); v = pv[i].copy(); t = p10[i]; k = rng.random(n) < f; v[k] = rng.choice(inn, k.sum()); j = rng.integers(0, len(pv), 5000)
                D = np.median(pv[j]) - np.median(v); Tc = (v < t).mean(); Tm = (pv[j] < p10[j]).mean(); seD = 1.2533 * v.std() / np.sqrt(n) if n else 0; seT = np.sqrt(Tc * (1 - Tc) / n + 1e-12)
                Ds.append(D); Rs.append(Tc / Tm); fire += int((D >= 0.15 and D >= 3 * seD) or (Tc >= 2 * Tm and (Tc - Tm) >= 3 * seT))
            cal[f'n={n}, planted {int(100 * f)}%'] = dict(mean_D=round(float(np.mean(Ds)), 3), mean_tail_ratio=round(float(np.mean(Rs)), 2), fires=fire / 200)
            print(f"  calibration n={n} planted {int(100 * f):2d}%: mean D {np.mean(Ds):+.3f}, tail ratio {np.mean(Rs):.2f}, NARROW in {100 * fire / 200:.0f}% of draws")
    res['calibration (plain B breaks with inside-word gaps planted)'] = cal
if MODE == 'phase2':
    import csv, os
    os.makedirs('out/widths', exist_ok=True); inn_all = np.array([x['w'] for x in inner]); allb = [r for r in rows if 'P' in r['u'] and re.fullmatch(r'[a-z]+', r['L']) and re.fullmatch(r'[a-z]+', r['R'])]
    for r in allb:
        if 'lg' not in r: r['lg'] = (gl(r['L']) or ['?'])[-1]; r['fg'] = (gl(r['R']) or ['?'])[0]
    TARGETS = [('a after -r', 'r', 'a', 'o', 'o after -r'), ('a after -s', 's', 'a', 'o', 'o after -s'), ('l after -y', 'y', 'l', None, 'every other vord after -y'), ('q after -y', 'y', 'q', None, 'every other vord after -y')]
    def sets(cell, lg, fg, comp, plain):
        S = [r for r in ok if CELL[cell](r) and (not plain or r['zmark'] == 1)]; c = [r for r in S if r['lg'] == lg and r['fg'] == fg]
        return c, [r for r in S if r['lg'] == lg and (r['fg'] == comp if comp else r['fg'] != fg)]
    out = {}; rowsout = []
    for cell in CELL:
        S = [r for r in ok if CELL[cell](r)]; ref = float(np.median([r['v'] for r in S if r['zmark'] == 1])); out[cell] = dict(breaks=len(S), median_all=round(float(np.median([r['v'] for r in S])), 3), median_plain=round(ref, 3)); print(cell, out[cell])
        for name, lg, fg, comp, cname in TARGETS:
            for plain in (False, True):
                c, m = sets(cell, lg, fg, comp, plain)
                if len(c) < 20 or len(m) < 20: continue
                r = compare(c, m, 7); r['comparison'] = cname; nm = sum(1 for x in allb if CELL[cell](x) and x['lg'] == lg and x['fg'] == fg and x['kind'] == 4); r['not_measured'] = nm
                r['quartiles_c'] = [round(float(q), 2) for q in np.quantile([x['v'] for x in c], [.25, .5, .75])]; EDG = [-9, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.5, 2.0, 99]
                r['hist_edges'] = EDG[1:-1]; r['hist_c'] = [round(float(h), 3) for h in np.histogram([x['v'] for x in c], EDG)[0] / len(c)]; r['hist_m'] = [round(float(h), 3) for h in np.histogram([x['v'] for x in m], EDG)[0] / len(m)]; r['scale_position'] = round((ref - r['median_c']) / (ref - float(np.median(inn_all))), 2)
                key = name + (' (marked certain only)' if plain else ''); out[cell][key] = r; show(f"{cell} | {key} vs {cname}", r)
                rowsout.append([cell, key, cname, r['n_c'], r['n_m'], r['median_c'], r['median_m'], r['D'], r['se_D'], r['tail_c'], r['tail_m'], r['tail_ratio'], r['tail_over_se'], r['median_pct_c'], r['median_pct_m'], r['in_one_box_or_touching_c'], r['not_measured'], r['scale_position'], r['reading'], r['route']])
    with open('out/widths/T13_contact_widths.csv', 'w', newline='') as fh:
        w = csv.writer(fh); w.writerow(['cell', 'contact', 'compared with', 'breaks', 'comparison breaks', 'median width', 'comparison median', 'D', 'SE of D', 'share very tight', 'comparison share very tight', 'tail ratio', 'tail difference in SEs', 'median percentile within scribe', 'comparison median percentile', 'share inside one word box or touching', 'not measured', 'position between an ordinary space (0) and an inside-word gap (1)', 'reading', 'route']); w.writerows(rowsout)
    # B against A at the same contact
    spec = {}
    for name, *_ in TARGETS:
        b = out['B, hands 2 and 3'].get(name); a = out['A, hand 1'].get(name)
        if not a or not b: continue
        d = b['D'] - a['D']; se = float(np.hypot(b['se_D'], a['se_D'])); spec[name] = dict(D_B=b['D'], D_A=a['D'], difference=round(d, 3), se=round(se, 3), ratio=round(d / se, 1) if se else None,
            reading='B-SPECIFIC' if (d >= 0.15 and d >= 2 * se) else 'SHARED' if abs(d) + 2 * se < 0.15 else 'INCONCLUSIVE'); print('  B against A |', name, spec[name])
    out['B against A (difference of D)'] = spec
    # inside-word reference for the same two letters, B pages of hands 2 and 3
    seen = collections.defaultdict(set)
    for x in inner: seen[x['f']].add((x['box'], x['word']))
    refi = {}
    for name, a, b in (('r then a', 'r', 'a'), ('s then a', 's', 'a'), ('y then l', 'y', 'l'), ('y then q', 'y', 'q'), ('r then o', 'r', 'o'), ('s then o', 's', 'o')):
        ws = [x['w'] for x in inner if x['Lang'] == 'B' and x['H'] in ('2', '3') and x['a'] == a and x['b'] == b]
        tot = sum(wd.count(a + b) for x_f, st in seen.items() for bx, wd in st if P['hdr'].get(x_f, {}).get('$L') == 'B' and P['hdr'].get(x_f, {}).get('$H') in ('2', '3'))
        refi[name] = dict(pairs_in_boxes_with_glyph_gaps=tot, measured=len(ws), share_with_a_measurable_gap=round(len(ws) / tot, 3) if tot else None, median=round(float(np.median(ws)), 2) if ws else None, p90=round(float(np.quantile(ws, .9)), 2) if ws else None)
        print('  inside one word |', name, refi[name])
    out['inside-word reference (same two letters inside one word box)'] = refi; out['inside-word gaps overall'] = dict(median=float(np.median(inn_all)), p90=float(np.quantile(inn_all, .9)))
    # two-way table of median widths (B, hands 2 and 3), cells with at least 30 breaks
    S = [r for r in ok if CELL['B, hands 2 and 3'](r)]; LG = ['y', 'n', 'r', 'l', 's', 'o', 'd', 'm']; FG = ['q', 'o', 'ch', 'sh', 'a', 'l', 'd', 'k', 't', 'y', 'r', 's', 'p', 'ckh', 'cth']; tab = collections.defaultdict(list)
    for r in S: tab[(r['lg'], r['fg'])].append(r)
    with open('out/widths/T13_width_table_B.csv', 'w', newline='') as fh:
        w = csv.writer(fh); w.writerow(['last glyph of the left vord', 'first glyph of the right vord', 'breaks', 'median width', 'share very tight', 'share marked doubtful in ZL3b', 'median percentile within scribe'])
        for a in LG:
            for b in FG:
                v = tab.get((a, b), [])
                if len(v) >= 30:
                    pc = [x['pct'] for x in v if x['kind'] == 0]; w.writerow([a, b, len(v), round(float(np.median([x['v'] for x in v])), 2), round(float(np.mean([x['tight'] for x in v])), 3), round(sum(x['zmark'] == 2 for x in v) / len(v), 3), float(np.median(pc)) if pc else ''])
    byf = collections.defaultdict(list); byl = collections.defaultdict(list)
    for r in S: byf[r['fg']].append(r); byl[r['lg']].append(r)
    out['by first glyph of the right vord (B, hands 2 and 3)'] = {k: dict(n=len(v), median=round(float(np.median([x['v'] for x in v])), 2), very_tight=round(float(np.mean([x['tight'] for x in v])), 3)) for k, v in sorted(byf.items(), key=lambda kv: -len(kv[1])) if len(v) >= 100}
    out['by last glyph of the left vord (B, hands 2 and 3)'] = {k: dict(n=len(v), median=round(float(np.median([x['v'] for x in v])), 2), very_tight=round(float(np.mean([x['tight'] for x in v])), 3)) for k, v in sorted(byl.items(), key=lambda kv: -len(kv[1])) if len(v) >= 100}
    print('  by first glyph:', {k: (v['median'], v['very_tight']) for k, v in out['by first glyph of the right vord (B, hands 2 and 3)'].items()}); print('  by last glyph:', {k: (v['median'], v['very_tight']) for k, v in out['by last glyph of the left vord (B, hands 2 and 3)'].items()})
    # power: plant inside-word gaps into a same-size sample drawn from the comparison set
    rng = np.random.default_rng(23); pw = {}
    for name, lg, fg, comp, cname in TARGETS:
        c, m = sets('B, hands 2 and 3', lg, fg, comp, False); n = len(c); pw[name] = {}
        for f in (0.0, 0.05, 0.10, 0.15, 0.20):
            fire = 0
            for d in range(60):
                smp = [dict(m[i]) for i in rng.integers(0, len(m), n)]
                for x in smp:
                    if rng.random() < f: x['v'] = float(rng.choice(inn_all)); x['tight'] = int(x['v'] < P10.get(x['atlas_scribe'] or 'all', P10['all']))
                fire += int(compare(smp, m, 100 + d, B=200)['reading'] == 'NARROW')
            pw[name][f'{int(100 * f)}%'] = round(fire / 60, 2)
        print('  power |', name, 'n', n, pw[name])
    out['power: share of 60 draws read NARROW when this share of breaks is replaced by inside-word gaps'] = pw; res.update(out)
json.dump(res, open(OUT, 'w'), indent=1)
