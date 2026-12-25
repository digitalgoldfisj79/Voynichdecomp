"""T19-D "the desk": replay Notation One's writer (s123, same seed) and log, for one page, what the scribe sees at every vord: the next four properties, their weights, the pick, and the parts of the vord.
The replay is checked against the saved build: the text must be identical.   Usage: python3 -I s127_desk.py [PLANT] [SOURCE] [LINES] [LATE] [BUILDPKL]"""
import sys, json, csv, pickle, collections, os, statistics as st
PLANT = sys.argv[1] if len(sys.argv) > 1 else 'Artemisia'; SOURCE = sys.argv[2] if len(sys.argv) > 2 else 'verse'; NL = int(sys.argv[3]) if len(sys.argv) > 3 else 4; LATE = sys.argv[4] if len(sys.argv) > 4 else str(10 ** 9); PK = sys.argv[5] if len(sys.argv) > 5 else 'work/T19_build.pkl'
src = open('scripts/s123_notation_one.py').read().split("\nif __name__ == '__main__':")[0]
old = "q = k if k - place[k] >= LATE else rng.choices(cq, [px(head(ents[i]), pos, prev) ** BETA for i in cq])[0]; "; assert old in src
src = src.replace(old, "wt = [px(head(ents[i]), pos, prev) ** BETA for i in cq]; q = k if k - place[k] >= LATE else rng.choices(cq, wt)[0]; LOG.append((pi, k, list(cq), wt, q, pos, prev, k - place[k] >= LATE)); ")
LOG = []; keep = sys.argv; sys.argv = ['s123', '20261222', '/dev/null', '4', '1', '8', 'mod', LATE]; ns = {'__name__': 'desk', 'LOG': LOG}; exec(compile(src, 's123_replay', 'exec'), ns); sys.argv = keep
B = pickle.load(open(PK, 'rb')); assert ns['BUILT'] == B['BUILT'], 'replay differs from the saved build'; print('replay identical to the saved build:', len(LOG), 'choices logged')
H = ns['H']; P104 = ns['P104']; pi = next(i for i, p in enumerate(ns['PAGES']) if p['plant'] == PLANT and p['source'] == SOURCE); words = H['texts'][SOURCE][PLANT]
# source word index of every entry (same rule as plant_entries: a tag repeated inside one run counts once)
idx, run, gap = [], [], 0
for i, (w, t) in enumerate(words):
    if t in P104:
        if run and gap > 2: run = []
        if not run or run[-1] != t: run.append(t); idx.append(i)
        gap = 0
    else: gap += 1
ents = [list(e) + [idx[j] if j < len(idx) else None] for j, e in enumerate(ns['PAGES'][pi]['entries'])]; NUM = {c: i + 1 for v in B['LISTS'].values() for i, c in enumerate(v)}; WHERE = ns['WHERE']; parse = ns['parse_key']
L_ = {('', ''): 'A', ('k', ''): 'B', ('t', ''): 'C', ('', 'b'): 'D', ('k', 'b'): 'E', ('t', 'b'): 'F'}; vords = [(li, j, w, ln['pf'] and j == 0) for li, ln in enumerate(B['BUILT'][pi]['lines']) for j, w in enumerate(ln['vords'])]; steps = []
for (p, k, cq, wt, q, pos, prev, due) in [x for x in LOG if x[0] == pi]:
    li, j, w, pf = vords[k]; tot = sum(wt); c = parse(w, pf); offered = [dict(concept=ents[i][0].split('/')[1], with_=(ents[i][2] or '').split('/')[-1], source_word=(words[ents[i][3]][0] if ents[i][3] is not None else None), at=ents[i][3], list=L_[WHERE[ents[i][0]]], number=NUM[ents[i][0]], chance=round(x / tot, 3)) for i, x in zip(cq, wt)]
    e = ents[q]; steps.append(dict(overdue=due, line=li + 1, place=j + 1, vord=w, before=prev, offered=offered, picked=e[0].split('/')[1], with_=(e[2] or '').split('/')[-1], source_word=(words[e[3]][0] if e[3] is not None else None), at=e[3], capital=c['cap'], start=c['D'], tall=c['G'], bench=c['B'], fused=c['fused'], leader=c['L'], sign=c['E'], list=L_[WHERE[e[0]]], number=NUM[e[0]])); ents.insert(k, ents.pop(q))
json.dump(dict(plant=PLANT, source=SOURCE, page=pi + 1, template=[n for _, n in ns['TMPL'][pi]], words=words[:90], steps=steps), open('work/s127_desk.json', 'w'), ensure_ascii=False, indent=1)
for s in steps:
    if s['line'] <= NL: print(s['line'], s['place'], s['vord'], '|', s['picked'], '+' + s['with_'] if s['with_'] else '', f"({s['source_word']} @{s['at']})", '| parts', [s[x] for x in ('capital', 'start', 'tall', 'bench', 'leader', 'sign')], 'fused' if s['fused'] else '', s['list'], s['number'], '| offered', [(o['source_word'], o['concept'], o['with_'], o['chance']) for o in s['offered']])
print('SOURCE', ' '.join(f"[{i}:{w}={t.split('/')[1]}]" if t else w for i, (w, t) in enumerate(words[:80])))
# how much of the leaf does the work
allv = [(w, ln['pf'] and j == 0) for pg in B['BUILT'] for ln in pg['lines'] for j, w in enumerate(ln['vords'])]; ps = [parse(w, pf) for w, pf in allv]; n = len(ps); sg = collections.Counter(p['E'] for p in ps); S_ = B['SIGNS']; acc = 0; cover = {}
for i, s in enumerate(S_): acc += sg[s]; cover[i + 1] = round(acc / n, 3)
starts = collections.Counter(p['D'] for p in ps); nz = [(s, round(c / n, 3)) for s, c in starts.most_common(14)]; ents_n = [sum(len(ln['vords']) for ln in pg['lines']) for pg in B['BUILT']]
facts = dict(vords=n, cover_by_first_signs={k: cover[k] for k in (4, 6, 8, 10, 12, 16, 20, 34)}, no_start=round(starts[''] / n, 3), starts_used=len([s for s in starts if s]), starts_in_list=len([d for d in B['DRESS'] if d]), commonest_starts=nz, leader_share=round(sum(1 for p in ps if p['L']) / n, 3), properties_per_page_median=st.median(ents_n), properties_per_page_range=(min(ents_n), max(ents_n)), list_sizes={L_[d]: len(v) for d, v in B['LISTS'].items()}, leaders=len(B['LEADERS']))
json.dump(facts, open('work/s127_facts.json', 'w'), ensure_ascii=False, indent=1); print(json.dumps(facts, ensure_ascii=False)); print('template line lengths of this page', [n_ for _, n_ in ns['TMPL'][pi]])
w = csv.writer(open('out/notation_one/T19_desk_steps.csv', 'w', newline='')); w.writerow(['line', 'place', 'vord', 'source word', 'property written', 'with what / how much', 'start (habit)', 'capital', 'tall sign', 'bench', 'leader', 'number sign', 'list', 'number', 'the next four on offer (chance of being picked)'])
for s in steps: w.writerow([s['line'], s['place'], s['vord'], s['source_word'], s['picked'], s['with_'], s['start'], s['capital'], s['tall'], s['bench'] + (' (one benched sign)' if s['fused'] else ''), s['leader'], s['sign'], s['list'], s['number'], '; '.join(f"{o['concept']}{' + ' + o['with_'] if o['with_'] else ''} ({o['source_word']}) {o['chance']:.2f}" for o in s['offered'])])
