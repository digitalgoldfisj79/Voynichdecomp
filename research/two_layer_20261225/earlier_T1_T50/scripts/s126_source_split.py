"""T19-L: Notation One split by source (Macer verse against Silvatico prose): the same links table and plain counts on each half, five writer draws.
Usage: python3 -I s126_source_split.py"""
import sys, re, json, pickle, collections, statistics as st
src = open('scripts/s60_yardstick.py').read().split("\nTEXTS = ")[0]; keep = sys.argv; sys.argv = ['s60', '/dev/null']; ns = {'__name__': 'Y'}; exec(compile(src, 's60_head', 'exec'), ns); sys.argv = keep
UNIT = re.compile(r'c[ktpf]h|ch|sh|[a-z]'); U = lambda w: UNIT.findall(w); ns['cl'] = lambda w: tuple(UNIT.findall(w)); arrays, table = ns['arrays'], ns['table']; R = collections.defaultdict(lambda: collections.defaultdict(list))
for di, pk in enumerate(['work/T19_build.pkl'] + [f'work/T19_build_s{i}.pkl' for i in (1, 2, 3, 4)]):
    B = pickle.load(open(pk, 'rb')); WH = {c: d for d, v in B['LISTS'].items() for c in v}
    for s in ('verse', 'silvatico'):
        pgs = [pg for pg in B['BUILT'] if pg['source'] == s]; pages = [[ln['vords'] for ln in pg['lines']] for pg in pgs]; ents = [e for pg in pgs for ln in pg['lines'] for e in ln['entries']]; toks = [w for p in pages for ln in p for w in ln]; t = table(arrays(pages), 20269200 + di); c = collections.Counter(toks); r = R[s]
        r['pages'].append(len(pgs)); r['vords'].append(len(toks)); r['join'].append(t['first 1']['after the word before']['excess']); r['place in line'].append(t['first 1']['place in line']['excess']); r['own vord'].append(t['first 1']['own word']['excess']); r['page link, two units'].append(t['first 2']['page']['excess'])
        r['types in the first 2,500 vords'].append(len(set(toks[:2500]))); r['ten commonest, share'].append(sum(v for _, v in c.most_common(10)) / len(toks)); r['benched entries, share'].append(sum(1 for e in ents if WH[e[0]][1]) / len(ents)); r['entries with a tall sign, share'].append(sum(1 for e in ents if WH[e[0]][0]) / len(ents)); r['entries with a leader, share'].append(sum(1 for e in ents if e[2]) / len(ents))
        r['mean length, glyph units'].append(st.mean(len(U(w)) for w in toks))
out = {}
for k in R['verse']:
    a, b = R['verse'][k], R['silvatico'][k]; sd = max(st.stdev(a), st.stdev(b)); d = st.mean(a) - st.mean(b); out[k] = dict(macer=round(st.mean(a), 4), macer_sd=round(st.stdev(a), 4), silvatico=round(st.mean(b), 4), silvatico_sd=round(st.stdev(b), 4), difference=round(d, 4), in_sd=round(d / sd, 1) if sd > 0 else None)
    print(f"{k:34s} Macer {st.mean(a):9.4f} (SD {st.stdev(a):.4f}) | Silvatico {st.mean(b):9.4f} (SD {st.stdev(b):.4f}) | difference {d:+.4f}" + (f" = {d / sd:+.1f} SD" if sd > 0 else ' (fixed by the content)'))
json.dump(out, open('work/s126_source_split.json', 'w'), indent=1)
