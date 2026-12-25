"""Fresh look, descriptive: the candidate 'code book'. Ed's crib pieces and the commonest whole vords on herbal A pages, with
frequency, position in the vord and page spread; Georgenberg red-keyword spread for comparison. No test. Usage: python3 -I s23_unit_table.py OUTDIR"""
import sys, os, re, json, csv, collections
import numpy as np
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
CRIB = ['ch', 'dy', 'ai', 'ok', 'ol', 'che', 'sh', 'in', 'ee', 'aiin', 'ot', 'qok', 'ar', 'al', 'or', 'she', 'ain', 'daiin', 'eey', 'chedy', 'edy', 'ey', 'qot', 'eedy', 'ody', 'hy', 'ct', 'ck', 'chy', 'chey', 'chol', 'qo']
BY = sorted(CRIB, key=len, reverse=True)
def seg(w):
    out, i = [], 0
    while i < len(w):
        for p in BY:
            if w.startswith(p, i): out.append(p); i += len(p); break
        else: out.append(w[i]); i += 1
    return out
d = json.load(open('ext/Voynichdecomp/voynich_transcriptions_slim.json')); lang = json.load(open('work/zl3b_folio_lang.json'))
fnum = lambda f: int(re.match(r'f(\d+)', f).group(1)); herb = lambda f: (1 <= fnum(f) <= 57 and f != 'f57v') or fnum(f) in (65, 66)
pages = {}
for f, Ls in d['pages'].items():
    if herb(f) and lang.get(f, ['?'])[0] == 'A':
        t = [w for r in Ls.values() for w in re.split(r'[ .]+', r.get('t', {}).get('ZLZB', '') or '') if w and re.fullmatch(r'[a-z]+', w)]
        if t: pages[f] = t
NP = len(pages); toks = [w for t in pages.values() for w in t]
uc = collections.Counter(); pos = collections.defaultdict(collections.Counter); upg = collections.defaultdict(set)
for f, t in pages.items():
    for w in t:
        s = seg(w)
        for i, u in enumerate(s):
            uc[u] += 1; upg[u].add(f)
            pos[u]['whole' if len(s) == 1 else 'first' if i == 0 else 'last' if i == len(s) - 1 else 'inside'] += 1
tot = sum(uc.values())
with open(f'{OUT}/Herbal_A_pieces.csv', 'w', newline='') as fh:
    w = csv.writer(fh); w.writerow(['piece', 'in_crib_32', 'count', 'share_of_all_pieces', 'as_first_piece', 'inside', 'as_last_piece', 'as_whole_vord', 'pages_with_it', 'page_spread'])
    for u, c in uc.most_common():
        w.writerow([u, int(u in CRIB), c, round(c / tot, 4)] + [round(pos[u][k] / c, 3) for k in ('first', 'inside', 'last', 'whole')] + [len(upg[u]), round(len(upg[u]) / NP, 3)])
wc = collections.Counter(toks); wpg = collections.defaultdict(set)
for f, t in pages.items():
    for x in set(t): wpg[x].add(f)
top = [x for x, _ in sorted(wc.items(), key=lambda z: (-z[1], z[0]))[:104]]; ts = set(top)
asfirst = collections.Counter(); aslast = collections.Counter()
for x in wc:
    if x in ts: continue
    for b in top:
        if len(b) >= 2 and len(x) > len(b):
            if x.startswith(b): asfirst[b] += wc[x]
            if x.endswith(b): aslast[b] += wc[x]
with open(f'{OUT}/Herbal_A_common_vords.csv', 'w', newline='') as fh:
    w = csv.writer(fh); w.writerow(['rank', 'vord', 'pieces', 'count', 'share_of_tokens', 'pages_with_it', 'page_spread', 'tokens_of_rarer_vords_starting_with_it', 'tokens_of_rarer_vords_ending_with_it'])
    for i, x in enumerate(top): w.writerow([i + 1, x, '·'.join(seg(x)), wc[x], round(wc[x] / len(toks), 4), len(wpg[x]), round(len(wpg[x]) / NP, 3), asfirst[x], aslast[x]])
with open(f'{OUT}/Three_pages_in_pieces.txt', 'w') as fh:
    for f in ('f2v', 'f9v', 'f14r'):
        fh.write(f'===== {f}\n')
        for k, r in d['pages'][f].items():
            ws = [x for x in re.split(r'[ .]+', r.get('t', {}).get('ZLZB', '') or '') if x]
            fh.write(f'{k:>4}  ' + '   '.join('·'.join(seg(x)) if re.fullmatch(r'[a-z]+', x) else x for x in ws) + '\n')
# Georgenberg red keywords: fields and chapters, parsed from the report's frequency table
txt = open('dl_drive/Georgenberg_Vocabulary.html.txt').read(); tab = txt.split('All vocabulary frequencies Category Red fields Chapters Rank interval', 1)[1].split('Method and sources')[0]
kw = [(m.group(1), int(m.group(2)), int(m.group(3))) for m in re.finditer(r'([a-z][a-z\- ]*?) (\d+) (\d+) \d+–\d+', tab)]
band = lambda v: [sum(x >= .8 for x in v), sum(.5 <= x < .8 for x in v), sum(.2 <= x < .5 for x in v), sum(x < .2 for x in v)]
conc = lambda c: [round(sum(sorted(c, reverse=True)[:k]) / sum(c), 3) for k in (1, 10, 20, 50)]
print('herbal A pages', NP, 'tokens', len(toks), 'types', len(wc), 'pieces per vord', round(tot / len(toks), 2), 'distinct units', len(uc))
print('PIECES   spread bands [>=80%, 50-80%, 20-50%, <20%]:', band([len(upg[u]) / NP for u in uc]), ' share of piece tokens from units on >=80% of pages:', round(sum(c for u, c in uc.items() if len(upg[u]) / NP >= .8) / tot, 3), ' concentration top1/10/20/50:', conc(list(uc.values())))
print('TOP-104 VORDS spread bands:', band([len(wpg[x]) / NP for x in top]), ' concentration over all tokens top1/10/20/50:', conc(list(wc.values())), ' top-104 share', round(sum(wc[x] for x in top) / len(toks), 3))
print('GEORGENBERG keywords parsed', len(kw), 'fields', sum(k[1] for k in kw), ' spread bands over 68 chapters:', band([k[2] / 68 for k in kw]), ' concentration top1/10/20/50:', conc([k[1] for k in kw]), ' fields per chapter', round(sum(k[1] for k in kw) / 68, 1))
print('pieces on >=80% of pages:', ' '.join(u for u, c in uc.most_common() if len(upg[u]) / NP >= .8))
print('top 25 vords with spread:', ' '.join(f'{x}:{len(wpg[x])}' for x in top[:25]))
json.dump(dict(pages=NP, tokens=len(toks), units=len(uc), piece_bands=band([len(upg[u]) / NP for u in uc]), vord_bands=band([len(wpg[x]) / NP for x in top]), kw_bands=band([k[2] / 68 for k in kw]), kw_n=len(kw)), open(f'{OUT}/summary.json', 'w'))
