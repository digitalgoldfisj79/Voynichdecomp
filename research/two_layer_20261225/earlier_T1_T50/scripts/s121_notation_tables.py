"""T18 tables: the one-leaf key, a worked page, the whole built text, the entries table and the scorecard, from work/T18_build.pkl and work/s120_v2_*.json.
Usage: python3 -I s121_notation_tables.py [PLANT]      PLANT = the plant shown on the worked page (default Artemisia)"""
import sys, re, json, csv, pickle, collections, os
PLANT = sys.argv[1] if len(sys.argv) > 1 else 'Artemisia'; B = pickle.load(open('work/T18_build.pkl', 'rb')); H = json.load(open('dl_gpt/slots/input/historical.json')); P104 = set(H['p104']); os.makedirs('out/notation', exist_ok=True)
UNIT = re.compile(r'c[ktpf]h|ch|sh|[a-z]'); U = lambda w: UNIT.findall(w); GAL = {'k', 't', 'p', 'f'}; FUSED = {'ckh': 'k', 'cth': 't', 'cph': 'p', 'cfh': 'f'}; BENCH = {'ch', 'sh'}; TALL = {'p': 't', 'f': 'k'}
SIGNS = B['SIGNS']; SS = set(SIGNS); MX = max(len(U(s)) for s in SIGNS); LISTS = B['LISTS']; NUM = {c: i + 1 for v in LISTS.values() for i, c in enumerate(v)}; INV = B['INV']
NAME = {('', ''): 'A  no tall sign, no bench: what it is good for (commonest)', ('k', ''): 'B  k: what it is good for (next)', ('t', ''): 'C  t: what it is good for (rarer)', ('', 'b'): 'D  bench: the part used', ('k', 'b'): 'E  k + bench: how it is prepared', ('t', 'b'): 'F  t + bench: how it is given'}
SHORT = {('', ''): 'A', ('k', ''): 'B', ('t', ''): 'C', ('', 'b'): 'D', ('k', 'b'): 'E', ('t', 'b'): 'F'}; nm = lambda c: c.split('/')[1].lower()
def read(w, pf=False):
    u = U(w); cap = ''
    if pf and len(u) > 1 and u[0] in GAL: cap = u[0]; u = u[1:]
    for k in range(min(len(u), MX), 0, -1):
        if ''.join(u[-k:]) in SS: break
    e = ''.join(u[-k:]); rest = u[:-k]; b = g = ''
    if rest and rest[-1] in BENCH: b = rest.pop()
    if rest and rest[-1] in GAL: g = rest.pop()
    elif not b and rest and rest[-1] in FUSED: g = rest.pop(); b = '(benched)'
    G = FUSED.get(g, g); d = (TALL.get(G, G), 'b' if b else ''); return dict(capital=cap, dress=''.join(rest), tall=g, bench=b, value=e, drawer=d, concept=INV[d].get(e))
# ---------------------------------------------------------------- the key
with open('out/notation/KEY_one_leaf.md', 'w') as fh:
    fh.write("# Notation Zero: the key (one leaf)\n\n**A built example. The signs were assigned by me on 22 Dec 2026. This key must not be used to read a Voynich page.**\n\n")
    fh.write("## How to read a vord (from the right)\n1. **Value.** Take the longest ending that is a sign of the counting sequence. It is a number.\n2. **Bench.** If ch or sh stands directly before the value, the vord is benched.\n"
             "3. **Tall sign.** If k or t stands directly before that, note it. Read p as t and f as k. A benched tall sign (cth, ckh, cph, cfh) directly before the value is a tall sign and a bench in one.\n4. **List.** Tall sign and bench together name one of six lists. The number picks the item.\n5. **Everything in front is dress.** Ignore it. On the first vord of a paragraph (marked ¶ in the built text), ignore a leading tall letter too.\n\n")
    fh.write("## The counting sequence\n" + '  '.join(f"{i + 1} **{s}**" for i, s in enumerate(SIGNS)) + "\n\n## The six lists\n")
    for d, v in LISTS.items(): fh.write(f"\n**{NAME[d]}**  \n" + '; '.join(f"{i + 1} {nm(c)} ({SIGNS[i]})" for i, c in enumerate(v)) + "\n")
    hb = B['habits']; fh.write("\n## How to write (the scribe's habits; none of this is read)\n- Start the vord as the hand likes after the vord before and at that place in the line (d, o, qo, y, s, ch, sh … or nothing): "
             f"{len(B['DRESS'])} starts in use.\n- sh may stand for ch (about one bench in four). A tall sign and its bench may be written as one benched sign.\n- On the first line of a paragraph p may stand for t and f for k.\n- Begin a paragraph with a tall capital.\n- Never write a vord that would read as another entry.\n")
# ---------------------------------------------------------------- entries table and built text
rows = []; txt = []
for pi, pg in enumerate(B['BUILT']):
    txt.append(f"## page {pi + 1}: {pg['plant']} ({'Macer, Georgenberg Hs. 150' if pg['source'] == 'verse' else 'Silvatico'})")
    for li, ln in enumerate(pg['lines']):
        txt.append(('¶ ' if ln['pf'] else '  ') + ' '.join(ln['vords']))
        for j, (w, (c, r)) in enumerate(zip(ln['vords'], ln['entries'])):
            p = read(w, ln['pf'] and j == 0); assert p['concept'] == c, (w, c, p)
            rows.append(dict(page=pi + 1, plant=pg['plant'], source=pg['source'], line=li + 1, place=j + 1, vord=w, capital=p['capital'], dress=p['dress'], tall=p['tall'], bench=p['bench'], value=p['value'], list=SHORT[p['drawer']], number=NUM[c], concept=nm(c), remedy=r))
    txt.append('')
open('out/notation/built_text.txt', 'w').write('\n'.join(txt)); w = csv.DictWriter(open('out/notation/T18_entries.csv', 'w', newline=''), fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
# ---------------------------------------------------------------- worked page
with open('out/notation/WORKED_PAGE.md', 'w') as fh:
    fh.write(f"# Worked page: {PLANT}\n\nSource words → entries (the 104) → vords → read back by the rule. `[x]` marks a source word tagged with one of the 104.\n")
    for pi, pg in enumerate(B['BUILT']):
        if pg['plant'] != PLANT: continue
        src = H['texts'][pg['source']][PLANT]; fh.write(f"\n## {PLANT} from {'Macer (Georgenberg Hs. 150)' if pg['source'] == 'verse' else 'Silvatico'}, built page {pi + 1}\n\n**Source, first 60 words:** " + ' '.join((f"[{w_}→{nm(t)}]" if t in P104 else w_) for w_, t in src[:60]) + "\n\n")
        for li, ln in enumerate(pg['lines'][:6]):
            fh.write(f"**Line {li + 1}:** `{' '.join(ln['vords'])}`\n\n| vord | dress | tall | bench | value | list | no. | reads |\n|---|---|---|---|---|---|---|---|\n")
            for j, (w_, (c, r)) in enumerate(zip(ln['vords'], ln['entries'])):
                p = read(w_, ln['pf'] and j == 0); fh.write(f"| {w_} | {(p['capital'] + '· ' if p['capital'] else '') + (p['dress'] or '–')} | {p['tall'] or '–'} | {p['bench'] or '–'} | {p['value']} | {SHORT[p['drawer']]} | {NUM[c]} | {nm(c)} |\n")
            fh.write('\n')
# ---------------------------------------------------------------- scorecard
J = lambda p: json.load(open(f'work/s120_v2_{p}.json')); inv, lk, gl, od, cs, sb = (J(p) for p in ('inventory', 'links', 'glue', 'order', 'consensus', 'subject')); lm = json.load(open('work/s120_v2m1_links.json'))
ex = lambda t, a, b: t[a][b]['excess']
SC = [('Read-back by the written rule', 'n/a', f"{B['readback'][0]} of {B['readback'][1]}", '100%', 'LANDS', 'required'),
      ('First cut kept by the T7 tool (root score)', '+0.77, kept in 60 of 60', f"{cs['root_score_mean']:+.2f}, kept in {cs['root_kept'].replace('/', ' of ')}", 'kept in every fit, +0.40 or more', 'LANDS', 'no'),
      ('Deeper cuts the same in every half (decided share)', '0.28', f"{cs['decided_share']:.2f}", '0.45 or less', 'LANDS', 'no'),
      ('Join, one glyph unit (bits)', f"{ex(lk['herbal_A'], 'first 1', 'after the word before'):.3f}", f"{ex(lk['built'], 'first 1', 'after the word before'):.3f}", '0.07 to 0.21', 'MISSES (just under)', 'YES (dress)'),
      ('Place in line, one unit (bits)', f"{ex(lk['herbal_A'], 'first 1', 'place in line'):.3f}", f"{ex(lk['built'], 'first 1', 'place in line'):.3f}", '0.05 to 0.15', 'LANDS (on the edge)', 'YES (dress)'),
      ('Page link, two units (bits)', f"{ex(lk['herbal_A'], 'first 2', 'page'):.3f}", f"{ex(lk['built'], 'first 2', 'page'):.3f}", '0.09 to 0.27', 'LANDS', 'no'),
      ('Own vord, start against end, one unit (bits)', f"{ex(lk['herbal_A'], 'first 1', 'own word'):.3f}", f"{ex(lk['built'], 'first 1', 'own word'):.3f}", '0.20 or less', 'LANDS', 'partly'),
      ('Free combination (T6 GLUE)', f"{gl['herbal_A']['glue']:.2f} (0.94 in the log)", f"{gl['built']['glue']:.2f}", '0.6 to 1.3', 'LANDS', 'no'),
      ('Pair order (T2), family-wise p', f"{od['herbal_A']['fw_p_S2']:.2f}", f"{od['built']['fw_p_S2']:.2f}", '0.05 or more', 'LANDS', 'no'),
      ('Vord types', inv['herbal_A']['types'], inv['built']['types'], 'within 25%', 'MISSES (41% short)', 'seen once (v1)'),
      ('Share of types seen once', inv['herbal_A']['once_share_of_types'], inv['built']['once_share_of_types'], 'within 25%', 'MISSES (33% short)', 'seen once (v1)'),
      ('Ten commonest vords, share of text', inv['herbal_A']['top10_share'], inv['built']['top10_share'], 'within 25%', 'LANDS', 'seen once (v1)')]
w = csv.writer(open('out/notation/T18_scorecard_first_draw.csv', 'w', newline='')); w.writerow(['row', 'herbal A', 'built notation, FIRST DRAW ONLY (superseded by T18_scorecard.csv)', 'registered: lands if', 'outcome as first read', 'tuned to it?']); w.writerows(SC)
EXTRA = [('Not registered: page link, one unit (bits)', ex(lk['herbal_A'], 'first 1', 'page'), ex(lk['built'], 'first 1', 'page')), ('Not registered: own vord, two units (bits)', ex(lk['herbal_A'], 'first 2', 'own word'), ex(lk['built'], 'first 2', 'own word')),
         ('Not registered: join, two units (bits)', ex(lk['herbal_A'], 'first 2', 'after the word before'), ex(lk['built'], 'first 2', 'after the word before')), ('Not registered: adjacent repeats', inv['herbal_A']['adjacent_repeat'], inv['built']['adjacent_repeat']),
         ('Not registered: mean length, glyph units', inv['herbal_A']['mean_units'], inv['built']['mean_units']), ('Not registered: types per 1,000 vords', inv['herbal_A']['types_per_1000'], inv['built']['types_per_1000']),
         ('Check, start drawn from the most specific context: join / place in line', '', f"{ex(lm['built'], 'first 1', 'after the word before'):.3f} / {ex(lm['built'], 'first 1', 'place in line'):.3f}"),
         ('Known answer: splitter cuts that are true ticket boundaries / true boundaries found / value boundary found', '', f"{cs['cut_precision']} / {cs['cut_recall']} / {cs['value_boundary_found']}"),
         ('Known answer: same plant from two sources, likeness of pages as written (same / other, SD, z)', '', f"{sb['vords as written']['same_plant']} / {sb['vords as written']['other_plant']}, {sb['vords as written']['null_sd']}, {sb['vords as written']['z']}")]
w.writerows([(a, b, c, '', '', '') for a, b, c in EXTRA])
for r in SC: print(' | '.join(str(x) for x in r))
for r in EXTRA: print(' | '.join(str(x) for x in r))
two = collections.Counter(pg['plant'] for pg in B['BUILT']); print('plants on two pages:', sorted(p for p, v in two.items() if v == 2))
print(open('out/notation/WORKED_PAGE.md').read()[:2600])
