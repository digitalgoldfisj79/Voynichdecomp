"""T70 driver: run Greshko's naibbe_v2.py as downloaded, with the tables CSV found in the working folder. Arg: config json."""
import sys, json, random, re, collections, io
sys.path.insert(0, '/home/claude/fresh_20261223/ext_naibbe/repo')
import naibbe_v2 as N   # reads references/naibbe_tables.csv from the working folder
cfg = json.load(open(sys.argv[1])); ent = cfg['entries']; out = []
for d in range(cfg['draws']):
    random.seed(cfg['seed'] + d); order = random.Random(cfg['seed'] * 7 + d).sample(range(len(ent)), len(ent)); toks = []; grams = []
    for i in order:
        cl = re.sub('[^a-z]', '', N.clean_line(ent[i]))
        if cl:
            pf = io.StringIO(); toks += N.encrypt_naibbe(cl, N.naibbe_tables, N.placeholder_to_glyph, use_78=(d >= 5), pre_plaintext_file=pf); grams += pf.getvalue().split()
        if len(toks) >= cfg['need']: break
    assert len(grams) == len(toks)
    two = sum(len(g) == 2 and (t in N.unigram_glyphs or len(N.bigram_catalog.get(t, ())) > 1) for g, t in zip(grams, toks))  # his rule reads a unigram vord as a unigram; only bigram vords can be misread
    out.append({'tokens': toks[:cfg['need']], 'two_readings': two / len(toks)})
json.dump(out, open(cfg['out'], 'w'))
