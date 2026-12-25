"""T19 tables for Notation One: the key, a worked page, the built text, the entries table, the five-draw scorecard, the attribution square and the look-ahead curve.
Reads work/T19_build.pkl, work/s124_one_summary.json, work/s124_square.json.     Usage: python3 -I s125_one_tables.py [PLANT] [BUILDPKL] [OUTDIR]"""
import sys, re, json, csv, pickle, collections, os, statistics as st
PLANT = sys.argv[1] if len(sys.argv) > 1 else 'Artemisia'; PKL = sys.argv[2] if len(sys.argv) > 2 else 'work/T19_build.pkl'; B = pickle.load(open(PKL, 'rb')); H = json.load(open('dl_gpt/slots/input/historical.json')); P104 = set(H['p104']); OUT = sys.argv[3] if len(sys.argv) > 3 else 'out/notation_one'; os.makedirs(OUT, exist_ok=True)
UNIT = re.compile(r'c[ktpf]h|ch|sh|[a-z]'); U = lambda w: UNIT.findall(w); GAL = {'k', 't', 'p', 'f'}; FUSED = {'ckh': 'k', 'cth': 't', 'cph': 'p', 'cfh': 'f'}; BENCH = {'ch', 'sh'}; TALL = {'p': 't', 'f': 'k'}
SIGNS = B['SIGNS']; SS = set(SIGNS); MX = max(len(U(s)) for s in SIGNS); LISTS = B['LISTS']; NUM = {c: i + 1 for v in LISTS.values() for i, c in enumerate(v)}; INV = B['INV']; LO = B['LEADER_OF']; MOD = {v: k for k, v in LO.items()}; LD = sorted((U(l) for l in B['LEADERS']), key=len, reverse=True)
NAME = {('', ''): 'A  no tall sign, no bench: what it is good for (commonest)', ('k', ''): 'B  k: what it is good for (next)', ('t', ''): 'C  t: what it is good for (rarer)', ('', 'b'): 'D  bench: the part used', ('k', 'b'): 'E  k + bench: how it is prepared', ('t', 'b'): 'F  t + bench: how it is given'}
SHORT = {('', ''): 'A', ('k', ''): 'B', ('t', ''): 'C', ('', 'b'): 'D', ('k', 'b'): 'E', ('t', 'b'): 'F'}; nm = lambda c: c.split('/')[1].lower()
def read(w, pf=False):
    u = U(w); cap = ''
    if pf and len(u) > 1 and u[0] in GAL: cap = u[0]; u = u[1:]
    for k in range(min(len(u), MX), 0, -1):
        if ''.join(u[-k:]) in SS: break
    e = ''.join(u[-k:]); rest = u[:-k]; b = g = ld = ''
    for l in LD:
        if len(rest) >= len(l) and rest[-len(l):] == l: ld = ''.join(l); rest = rest[:-len(l)]; break
    if rest and rest[-1] in BENCH: b = rest.pop()
    if rest and rest[-1] in GAL: g = rest.pop()
    elif not b and rest and rest[-1] in FUSED: g = rest.pop(); b = '(benched)'
    G = FUSED.get(g, g); d = (TALL.get(G, G), 'b' if b else ''); return dict(capital=cap, dress=''.join(rest), tall=g, bench=b, leader=ld, value=e, drawer=d, concept=INV[d].get(e), mod=MOD.get(ld))
with open(f'{OUT}/KEY_one_leaf.md', 'w') as fh:
    fh.write("# Notation One: the key (one leaf)\n\n**A built example. The signs were assigned by me on 22 Dec 2026. This key must not be used to read a Voynich page.**\n\n")
    fh.write("## How to read a vord (from the right)\n1. **Value.** Take the longest ending that is a sign of the counting sequence. It is a number.\n2. **Leader.** If a leader sign stands directly before the value, take the longest one. It is an item of the seventh list: with what, or how much.\n"
             "3. **Bench.** If ch or sh stands directly before that, the vord is benched.\n4. **Tall sign.** If k or t stands directly before that, note it. Read p as t and f as k. A benched tall sign (cth, ckh, cph, cfh) is a tall sign and a bench in one.\n"
             "5. **List.** Tall sign and bench together name one of six lists. The number picks the item.\n6. **Everything in front is dress.** Ignore it. On the first vord of a paragraph (marked ¶ in the built text), ignore a leading tall letter too.\n\n")
    fh.write("## The counting sequence (simple signs only)\n" + '  '.join(f"{i + 1} **{s}**" for i, s in enumerate(SIGNS)) + "\n\n## The seventh list: leaders\n- **e row, what it is taken in:** " + '; '.join(f"{l} {LO_k.split('/')[1]}" for LO_k, l in LO.items() if l in B['LEAD_E'])
             + "\n- **od row, how much:** " + '; '.join(f"{l} {LO_k.split('/')[1]}" for LO_k, l in LO.items() if l in B['LEAD_O']) + "\n\n## The six lists\n")
    for d, v in LISTS.items(): fh.write(f"\n**{NAME[d]}**  \n" + '; '.join(f"{i + 1} {nm(c)} ({SIGNS[i]})" for i, c in enumerate(v)) + "\n")
    fh.write(f"\n## How to write (the scribe's habits; none of this is read)\n- You may write any of the next {B['W']} properties: take the one that follows best from the vord just written and suits the place in the line.{' Nothing may be written more than ' + str(B['LATE']) + ' places after its turn in the source.' if B.get('LATE', 10 ** 9) < 10 ** 9 else ''}\n- Start the vord as the hand likes ({len(B['DRESS'])} starts in use, or none).\n"
             "- sh may stand for ch. A tall sign and its bench may be written as one benched sign. On the first line of a paragraph p may stand for t and f for k. Begin a paragraph with a tall capital.\n- Never write a vord that would read as another entry.\n")
rows = []; txt = []
for pi, pg in enumerate(B['BUILT']):
    txt.append(f"## page {pi + 1}: {pg['plant']} ({'Macer, Georgenberg Hs. 150' if pg['source'] == 'verse' else 'Silvatico'})")
    for li, ln in enumerate(pg['lines']):
        txt.append(('¶ ' if ln['pf'] else '  ') + ' '.join(ln['vords']))
        for j, (w, (c, r, m)) in enumerate(zip(ln['vords'], ln['entries'])):
            p = read(w, ln['pf'] and j == 0); assert p['concept'] == c and p['mod'] == m, (w, c, m, p)
            rows.append(dict(page=pi + 1, plant=pg['plant'], source=pg['source'], line=li + 1, place=j + 1, vord=w, capital=p['capital'], dress=p['dress'], tall=p['tall'], bench=p['bench'], leader=p['leader'], value=p['value'], list=SHORT[p['drawer']], number=NUM[c], concept=nm(c), with_or_how_much=(m.split('/')[1] if m else ''), remedy=r))
    txt.append('')
open(f'{OUT}/built_text.txt', 'w').write('\n'.join(txt)); w = csv.DictWriter(open(f'{OUT}/T19_entries.csv', 'w', newline=''), fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
with open(f'{OUT}/WORKED_PAGE.md', 'w') as fh:
    fh.write(f"# Worked page: {PLANT} in Notation One\n\nThe scribe may write any of the next {B['W']} properties, so the vords do not follow the source word for word. `[x→y]` marks a source word tagged with one of the 104; `{{x→y}}` a medium or grade that is written.\n")
    for pi, pg in enumerate(B['BUILT']):
        if pg['plant'] != PLANT: continue
        src = H['texts'][pg['source']][PLANT]; fh.write(f"\n## {PLANT} from {'Macer (Georgenberg Hs. 150)' if pg['source'] == 'verse' else 'Silvatico'}, built page {pi + 1}\n\n**Source, first 60 words:** " + ' '.join((f"[{w_}→{nm(t)}]" if t in P104 else f"{{{w_}→{t.split('/')[1]}}}" if t in LO else w_) for w_, t in src[:60]) + "\n\n")
        for li, ln in enumerate(pg['lines'][:6]):
            fh.write(f"**Line {li + 1}:** `{' '.join(ln['vords'])}`\n\n| vord | dress | tall | bench | leader | value | list | no. | reads |\n|---|---|---|---|---|---|---|---|---|\n")
            for j, (w_, (c, r, m)) in enumerate(zip(ln['vords'], ln['entries'])):
                p = read(w_, ln['pf'] and j == 0); fh.write(f"| {w_} | {(p['capital'] + '· ' if p['capital'] else '') + (p['dress'] or '–')} | {p['tall'] or '–'} | {p['bench'] or '–'} | {p['leader'] or '–'} | {p['value']} | {SHORT[p['drawer']]} | {NUM[c]} | {nm(c)}{' + ' + m.split('/')[1] if m else ''} |\n")
            fh.write('\n')
# ---------------------------------------------------------------- scorecard, square, curve
if PKL != 'work/T19_build.pkl': print('key, worked page, text and entries written to', OUT); sys.exit()
Sm = json.load(open('work/s124_one_summary.json')); SQ = json.load(open('work/s124_square.json')); HA = Sm['herbal_A']; ZM = Sm['zero_mean']; R = Sm['rows']; D = ('n1', 'n1s1', 'n1s2', 'n1s3', 'n1s4')
ROWS = [('root', 'First cut: root score (kept in every fit of every draw)', 'kept always, +0.40 or more'), ('decided', 'Deeper cuts the same in every half (decided share)', '0.45 or less'), ('join', 'Join, one glyph unit (bits)', '0.07 to 0.21'), ('line', 'Place in line, one unit (bits)', '0.05 to 0.15'),
        ('page2', 'Page link, two units (bits)', '0.09 to 0.27'), ('own1', 'Own vord, start against end, one unit (bits)', '0.20 or less'), ('glue', 'Free combination (T6 GLUE)', '0.6 to 1.3'), ('order_p', 'Pair order (T2), family-wise p', '0.05 or more'),
        ('types', 'Vord types', 'within 25% (1,590 to 2,649)'), ('once', 'Share of types seen once', 'within 25% (0.517 to 0.861)'), ('top10', 'Ten commonest vords, share of text', 'within 25% (0.148 to 0.246)'), ('page1', 'Not registered: page link, one unit (bits)', ''), ('adj', 'Not registered: adjacent repeats', '')]
w = csv.writer(open(f'{OUT}/T19_scorecard.csv', 'w', newline='')); w.writerow(['row', 'herbal A', 'Notation Zero: mean of five draws', 'Notation One: mean of five draws', 'SD of five draws', 'draw 1', 'draw 2', 'draw 3', 'draw 4', 'draw 5', 'bare control (no start)', 'One as a share of herbal A', 'registered band'])
w.writerow(['Read-back of entry and leader', 'n/a', '6465 of 6465', '6465 of 6465', '', 6465, 6465, 6465, 6465, 6465, '6465 of 6465', '', '100%'])
for k, name, band in ROWS:
    v = [R[d][k] for d in D]; w.writerow([name, round(HA[k], 4), round(ZM[k], 4) if k in ZM else '', round(st.mean(v), 4), round(st.stdev(v), 4)] + [round(x, 4) for x in v] + [round(R['n1bare'][k], 4), round(st.mean(v) / HA[k], 2), band])
w = csv.writer(open(f'{OUT}/T19_square.csv', 'w', newline='')); ks = ['decided', 'join', 'line', 'page2', 'types', 'once', 'glue', 'root']; w.writerow(['build (five draws each: mean, SD)'] + [x for k in ks for x in (k, k + ' SD')])
for nm_, d in SQ.items(): w.writerow([nm_] + [x for k in ks for x in d[k]])
w = csv.writer(open(f'{OUT}/T19_curve.csv', 'w', newline='')); w.writerow(['look-ahead and power (one draw each)', 'join', 'place in line', 'page link two units', 'own vord', 'pair order p', 'pair order best z', 'types', 'adjacent repeats'])
for nm_, d in Sm['curve'].items(): w.writerow([nm_] + [d[k] for k in ('join', 'line', 'page2', 'own1', 'order_p', 'order_z', 'types', 'adj')])
sb = json.load(open('work/s120_n1_subject.json')); print('same plant twice:', json.dumps(sb)[:700]); print(open(f'{OUT}/WORKED_PAGE.md').read()[:2300])
