"""T43: T38's echo measure on period texts cut the same way as the manuscript: opening (first unit, or its three balanced classes) against ending (last two units), words of three units or more.
Texts are poured into the line layout of the 27 language B herbal pages, so 'near' means the same thing everywhere.   Usage: python3 -I s340_echo_texts.py PART OUTJSON [NSIM]
PART = known | dev | held | ms | herb0 | herb1 | ctx0 | ctx1.   Every corpus is also run with its words shuffled across the chunk (same layout): its own negative."""
import sys, os, re, json, pickle, random, collections, importlib.util, unicodedata, numpy as np
os.chdir('/home/claude'); PART, OUTF = sys.argv[1], sys.argv[2]; NS = int(sys.argv[3]) if len(sys.argv) > 3 else 20; sys.argv = ['x', 'none']
sp = importlib.util.spec_from_file_location('K', 'scripts/s291_kind_bounds.py'); K = importlib.util.module_from_spec(sp); sp.loader.exec_module(K)
RB = pickle.load(open('work/T37/real_herbalB.pkl', 'rb'))['BUILT']; LAYOUT = [(pg['source'], [len(ln['vords']) for ln in pg['lines']]) for pg in RB]; ROOM = sum(n for _, ls in LAYOUT for n in ls)
STATE = dict(units=K.U, cls={})
_read0 = K.read
def read(w, how):
    if how in ('c3l2', 'f1l2'):
        u = STATE['units'](w)
        if len(u) < 3: return None
        return ((STATE['cls'].get(u[0], 'c') if how == 'c3l2' else u[0]), ''.join(u[-2:]))
    return _read0(w, how)
K.read = read
def classes(pages):
    """first units ranked by frequency, each dealt to the lightest of three classes"""
    c = collections.Counter(STATE['units'](w)[0] for _, ls in pages for ln in ls for w in ln if K.ok(w) and len(STATE['units'](w)) >= 3); m = {'a': 0, 'b': 0, 'c': 0}; out = {}
    for g, n in c.most_common(): k = min(m, key=lambda x: (m[x], x)); out[g] = k; m[k] += n
    return out
def pour(words):
    it = iter(words); return [(nm, [[next(it) for _ in range(n)] for n in ls]) for nm, ls in LAYOUT]
def fix(w): return re.sub(r'[^a-z]', '', unicodedata.normalize('NFKD', w.replace('ß', 'ss').replace('ſ', 's')).lower())
rg = np.random.default_rng(43); OUT = {}; letters = lambda w: list(w)
def run(name, pages, units, meta, hows=('c3l2',)):
    STATE['units'] = units; STATE['cls'] = classes(pages); o = dict(meta)
    for how in hows:
        T = K.tokens(pages, how); s = K.shares(K.measure(T, rg, NS, (0.25, 0.5, 1.0))); o[how] = dict(local=s['local']['share'], local_sd=s['local']['sd_share'], near=s['near']['share'], near_sd=s['near']['sd_share'], sheet=s['sheet']['share'], page=s['page']['share'], far=s['far']['share'], n=s['near']['n'], grouped=s['near']['vords'], kinds=s['near']['kinds'])
    OUT[name] = o; a = o['c3l2']; print(f"{name[:58]:58s} LOCAL {a['local']:+.3f} (SD {a['local_sd']:.3f}) | near {a['near']:+.3f} sheet {a['sheet']:+.3f} far {a['far']:+.3f} | {a['n']} words, {a['grouped']} with a same-ending neighbour" + (f" | first unit itself: LOCAL {o['f1l2']['local']:+.3f} (SD {o['f1l2']['local_sd']:.3f})" if 'f1l2' in o else ''), flush=True)
    json.dump(OUT, open(OUTF, 'w'), indent=1)
if PART == 'known':
    for nm, pth in (('KNOWN ANSWER: V5 draw 0, kind IS content', 'work/T37/build_v5_0.pkl'), ('KNOWN ANSWER: V6 draw 0, kind dealt freely to properties', 'work/T37/build_v6_0.pkl'), ('KNOWN ANSWER: V9 draw 0, kind chosen at the pen', 'work/T40/build_w9_0.pkl'), ('KNOWN ANSWER: V8 draw 0, kind chosen at the pen', 'work/T39/build_w8_0.pkl')): run(nm, K.built(pth, 'herbalB'), K.U, dict(group='known answer'), ('c3l2', 'f1l2'))
def shuf(words, seed): w = list(words); random.Random(seed).shuffle(w); return w
def both(name, words, units, meta, hows=('c3l2',), seed=7):
    run(name, pour(words), units, dict(meta, order='as written'), hows); run(name + ' | SHUFFLED', pour(shuf(words, seed)), units, dict(meta, order='shuffled'), ('c3l2',))
def pagestock(words, seed, V=60):
    """known answer: every page draws on its own stock of V word forms, taken by the text's own frequencies"""
    r = random.Random(seed); c = collections.Counter(words); ks = list(c); ws = [c[k] for k in ks]; out = []
    for nm, ls in LAYOUT:
        st_ = list(dict.fromkeys(r.choices(ks, ws, k=V * 3)))[:V]; w2 = [c[k] for k in st_]; out += r.choices(st_, w2, k=sum(ls))
    return out
if PART == 'ms':
    vs = [w for pg in RB for ln in pg['lines'] for w in ln['vords']]
    both('MANUSCRIPT, plain cut: the 27 language B herbal pages', vs, K.U, dict(group='manuscript'), ('c3l2', 'f1l2'))
    for nm, ws in (('MANUSCRIPT, T38 cut (kind of body against ending)', vs), ('MANUSCRIPT, T38 cut | SHUFFLED', shuf(vs, 7))):
        T_ = K.tokens(pour(ws), 'kind'); s_ = K.shares(K.measure(T_, rg, NS, (0.25, 0.5, 1.0))); OUT[nm] = dict(group='manuscript', order='shuffled' if 'SHUFFLED' in nm else 'as written', kind=dict(local=s_['local']['share'], local_sd=s_['local']['sd_share'], near=s_['near']['share'], sheet=s_['sheet']['share'], far=s_['far']['share'], n=s_['near']['n'], grouped=s_['near']['vords'])); print(f"{nm:58s} LOCAL {s_['local']['share']:+.3f} (SD {s_['local']['sd_share']:.3f}) | near {s_['near']['share']:+.3f} sheet {s_['sheet']['share']:+.3f}", flush=True)
    json.dump(OUT, open(OUTF, 'w'), indent=1)
if PART in ('dev', 'held'):
    T = pickle.load(open('work/T28_texts.pkl', 'rb'))['T']; k = 'ENI Enikel Weltchronik 1397' if PART == 'dev' else 'DUT karelendeelegast A'; ws = [x for x in (fix(w) for b in T[k]['blocks'] for l in b for w in l) if x][:ROOM]
    both(f'{PART}: {k}', ws, letters, dict(group='known answer for the text cut')); run(f'{PART}: {k} | K+ every page its own stock of 60 forms', pour(pagestock(ws, 11)), letters, dict(group='known answer for the text cut', order='page stock'))
if PART.startswith(('herb', 'ctx')):
    T = pickle.load(open('work/T28_texts.pkl', 'rb'))['T']; H = json.load(open('dl_gpt/slots/input/historical.json')); TX = collections.OrderedDict()
    W = lambda k: [x for x in (fix(w) for b in T[k]['blocks'] for l in b for w in l) if x]
    if PART.startswith('herb'):
        for k in ('GEO Macer, verse herbal', 'GEO Judocus prose 1418', 'GEO Judocus prose 1425', 'GEO two-column prose 1432'): TX[k] = (W(k), 'period herbal or medical', T[k]['lang'])
        TX['Gart der Gesundheit, Ulm 1487 (OCR)'] = ([x for x in (fix(w) for w in open('work/gart_ulm_1487_ocr.txt', encoding='utf-8').read().split()) if x], 'period herbal or medical', 'German')
        for t in ('silvatico', 'simon', 'dictionary'): TX[f'tagged source: {t}'] = ([x for x in (fix(K_) for ents in H['texts'][t].values() for K_, _ in ents) if x], 'period herbal or medical', 'Latin')
        jobs = [(k, i, c) for k, (ws, g, lg) in TX.items() for i, c in enumerate((lambda n: [int(round(j * (len(ws) - ROOM) / max(1, n - 1))) if n > 1 else 0 for j in range(n)])(min(4, len(ws) // ROOM)))]
    else:
        fixed = ['ReF F001', 'ReF F116', 'ReF F120', 'ReF F073', 'ReF F088', 'ENI Enikel Weltchronik 1397', 'DUT karelendeelegast A', 'DUT martijn A', 'DUT scolastica A']
        pool = sorted(k for k, v in T.items() if (k.startswith('ReM') or k.startswith('NLB') or (k.startswith('ReF') and str(v.get('date'))[:2] in ('14', '15'))) and k not in fixed and sum(len(l) for b in v['blocks'] for l in b) >= ROOM + 200)
        pick = random.Random(20261223).sample(pool, 40)
        for k in fixed + pick: TX[k] = (W(k), 'period, not a herbal' + (' (natural or medical)' if k in fixed[:5] else ''), T[k]['lang'])
        jobs = [(k, 0, max(0, (len(ws) - ROOM) // 2)) for k, (ws, g, lg) in TX.items() if len(ws) >= ROOM]
    half = int(PART[-1])
    for ji, (k, i, c) in enumerate(jobs):
        if ji % 2 != half: continue
        ws, g, lg = TX[k]; both(f'{k} | chunk {i + 1}', ws[c:c + ROOM], letters, dict(group=g, lang=lg, text=k, start=c, title=str(T[k].get('title'))[:70] if k in T else ''), ('c3l2', 'f1l2') if (PART.startswith('herb') and i == 0) else ('c3l2',), seed=7 + i)
