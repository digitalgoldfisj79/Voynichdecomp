"""T8-I: the period-yardstick rows for herbal A and the generator with vords split into glyph units (ch, sh, benched gallows single)
instead of EVA characters.  Functions of s60_yardstick.py loaded unchanged; only the splitter is replaced.   Usage: python3 -I s67_glyph_units.py OUTJSON"""
import sys, json, re, statistics as st
OUT = sys.argv[1]
src = open('scripts/s60_yardstick.py').read().split("\nTEXTS = ")[0]; sys.argv = ['s60', '/dev/null']; ns = {'__name__': 'Y'}; exec(compile(src, 's60_head', 'exec'), ns)
UNIT = re.compile(r'c[ktpf]h|ch|sh|[a-z]'); ns['cl'] = lambda w: tuple(UNIT.findall(w)); L, arrays, table = ns['L'], ns['arrays'], ns['table']
res = {'herbal A': table(arrays(L.vms_pages(L.sections()['herbal A'])), 20269000)}
for k in (1, 2, 3, 4, 5): res[f'generator seed {k}'] = table(arrays(L.ts_pages(f'work/timm_herbal/herbal_selfcite_seed{k}.txt', True)[0]), 20269000 + k)
old = json.load(open('work/s60_yardstick.json')); json.dump(res, open(OUT, 'w'), indent=1)
for f in ('first 1', 'first 2'):
    for k in ('place in line', 'page', 'after the word before', 'own word'):
        h = res['herbal A'][f][k]['excess']; g = [res[f'generator seed {i}'][f][k]['excess'] for i in (1, 2, 3, 4, 5)]; ho = old['herbal A']['table'][f][k]['excess']; go = st.mean(old[f'generator seed {i}']['table'][f][k]['excess'] for i in (1, 2, 3, 4, 5))
        print(f"{f} | {k:22s} | herbal A glyph units {h:+.3f} (z {res['herbal A'][f][k]['z']:+.0f}; EVA characters {ho:+.3f}; change {100 * (h - ho) / ho:+.0f}%) | generator {st.mean(g):+.3f} SD {st.stdev(g):.3f} (EVA {go:+.3f})")
print('entropy first 1:', res['herbal A']['first 1']['entropy'], 'EVA', old['herbal A']['table']['first 1']['entropy'], '| last 1:', res['herbal A']['last 1']['entropy'], 'EVA', old['herbal A']['table']['last 1']['entropy'])
