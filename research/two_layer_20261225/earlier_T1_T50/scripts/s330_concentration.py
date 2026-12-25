"""T42: how concentrated are the commonest items?  Windows of 1,500 running words in text order; in each: share carried by the commonest item, the 3, 10 and 30 commonest, and the bits.
Readings of a text: W whole words; L1 / L2 / L3 last one, two, three letters; C content words (function words struck out; file work/T42/stop.json, made by hand from each text's forty commonest forms);
TAG (the five tagged sources only) the tagged words alone, by tag.   Manuscript halves: whole vords, the ending by the T38 rule, last one, two, three glyphs.
Usage: python3 -I s330_concentration.py tops|run"""
import sys, os, re, json, pickle, collections, math, statistics as st, unicodedata, csv, importlib.util
os.chdir('/home/claude'); MODE = sys.argv[1]; W = 1500; TARGET = None
SPECIAL = {'ꝯ': 'con', 'ꝑ': 'per', 'ꝓ': 'pro', 'ꝗ': 'quod', '⁊': 'et', 'ꝛ': 'r', 'ſ': 's', 'ʒ': 'z', 'Ʒ': 'z', 'ꝝ': 'rum', 'ꝫ': 'z', 'ꝰ': 'us', 'ı': 'i', 'ƚ': 'l', 'ꝉ': 'l', 'ꝙ': 'quod', 'ꝭ': 'is', 'þ': 'th'}
def clean(w):
    for a, b in SPECIAL.items(): w = w.replace(a, b)
    w = unicodedata.normalize('NFKD', w).lower(); return ''.join(c for c in w if c.isalpha())
def prof(items):
    """mean and SD over windows of W items"""
    R = []
    for i in range(0, len(items) - W + 1, W):
        c = collections.Counter(items[i:i + W]); v = sorted(c.values(), reverse=True); R.append((v[0] / W, sum(v[:3]) / W, sum(v[:10]) / W, sum(v[:30]) / W, -sum(x / W * math.log2(x / W) for x in v), len(v)))
    if not R: return None
    m = [st.mean(r[k] for r in R) for k in range(6)]; s = [st.stdev(r[k] for r in R) if len(R) > 1 else float('nan') for k in range(6)]; return dict(windows=len(R), t1=m[0], t3=m[1], t10=m[2], t30=m[3], bits=m[4], types=m[5], sd=s[:4])
def one(items): c = collections.Counter(items); n = len(items); v = sorted(c.values(), reverse=True); return dict(windows=1, n=n, t1=v[0] / n, t3=sum(v[:3]) / n, t10=sum(v[:10]) / n, t30=sum(v[:30]) / n, bits=-sum(x / n * math.log2(x / n) for x in v), types=len(v), sd=[float('nan')] * 4)
# ------------------------------------------------------------------ texts
TX = collections.OrderedDict()                                                   # name -> dict(words, group, lang, date, note[, tags])
T = pickle.load(open('work/T28_texts.pkl', 'rb'))['T']
for k, v in T.items():
    ws = [w for b in v['blocks'] for l in b for w in l]; d = str(v.get('date'))
    if k.startswith('GEO'): g = 'period herbal or medical (Georgenberg Hs. 150, read from the images)'
    elif k.startswith(('ENI', 'DUT', 'NLB', 'ReM')) or (k.startswith('ReF') and d[:2] in ('14', '15')) or k.startswith('BAL'): g = 'period, not a herbal'
    else: continue
    TX[k] = dict(words=ws, group=g, lang=v.get('lang'), date=d, note=str(v.get('title'))[:80])
TX['Gart der Gesundheit, Ulm 1487 (OCR)'] = dict(words=[x for x in (clean(w) for w in open('work/gart_ulm_1487_ocr.txt', encoding='utf-8').read().split()) if x], group='period herbal or medical (print, OCR)', lang='German', date='1487', note='BSB bsb00048197, tesseract frak2021; OCR noise not corrected')
H = json.load(open('dl_gpt/slots/input/historical.json'))
for t, v in H['texts'].items():
    pairs = [(clean(w), tg) for ents in v.values() for w, tg in ents]; pairs = [(w, tg) for w, tg in pairs if w]
    TX[f'tagged source: {t}'] = dict(words=[w for w, _ in pairs], tags=[tg for _, tg in pairs if tg and tg in set(H['p104'])], group='period herbal or medical (the five tagged sources of the builds)', lang='Latin', date='', note='as held in historical.json')
if MODE == 'tops':
    out = {}
    for k, v in TX.items():
        if v['group'].startswith('period herbal'): c = collections.Counter(v['words']); n = len(v['words']); out[k] = [(w, x, round(x / n, 4)) for w, x in c.most_common(40)]; print(f"\n{k} ({n} words): " + ' '.join(f"{w}:{x}" for w, x in c.most_common(40)))
    json.dump(out, open('work/T42/tops.json', 'w'), ensure_ascii=False, indent=0); sys.exit()
STOP = json.load(open('work/T42/stop.json')); RES = collections.OrderedDict()
def readings(ws, lang):
    s = set(STOP.get(lang, [])); R = dict(W=ws, L1=[w[-1:] for w in ws], L2=[w[-2:] for w in ws], L3=[w[-3:] for w in ws])
    if s: R['C'] = [w for w in ws if w not in s]
    return R
for k, v in TX.items():
    RES[k] = dict(group=v['group'], lang=v['lang'], date=v['date'], note=v['note'], n=len(v['words']), r={})
    for rd, items in readings(v['words'], v['lang'] if v['group'].startswith('period herbal') else None).items():
        p = prof(items)
        if p: RES[k]['r'][rd] = p
    if 'tags' in v:
        p = prof(v['tags']) or (one(v['tags']) if len(v['tags']) >= 500 else None)
        if p: RES[k]['r']['TAG'] = p
    if 'C' in RES[k]['r']: RES[k]['struck_share'] = 1 - len(readings(v['words'], v['lang'])['C']) / len(v['words'])
# ------------------------------------------------------------------ the manuscript halves
sys.argv = ['x', 'none']; sp = importlib.util.spec_from_file_location('K', 'scripts/s291_kind_bounds.py'); K = importlib.util.module_from_spec(sp); sp.loader.exec_module(K); U = re.compile(r'c[ktpf]h|ch|sh|[a-z]').findall; MS = {}
for h in ('A', 'B'):
    vs = [w for pg in pickle.load(open(f'work/T37/real_herbalBh{h}.pkl', 'rb'))['BUILT'] for ln in pg['lines'] for w in ln['vords']]; ok = [w for w in vs if K.read(w, 'ending')]
    MS[h] = dict(n=len(ok), r=dict(W=one(ok), END=one([K.read(w, 'ending')[0] for w in ok]), L1=one([''.join(U(w)[-1:]) for w in ok]), L2=one([''.join(U(w)[-2:]) for w in ok]), L3=one([''.join(U(w)[-3:]) for w in ok])))
KEYS = ('t1', 't3', 't10', 't30'); TARGET = {k: (MS['A']['r']['END'][k] + MS['B']['r']['END'][k]) / 2 for k in KEYS}; D = lambda p: sum(abs(p[k] - TARGET[k]) for k in KEYS) / 4
for k in RES:
    for rd, p in RES[k]['r'].items(): p['D'] = D(p)
for h in MS:
    for rd, p in MS[h]['r'].items(): p['D'] = D(p)
json.dump(dict(target=TARGET, manuscript=MS, texts=RES, W=W), open('work/T42/local.json', 'w'), indent=1, ensure_ascii=False)
print('target (endings by rule, mean of halves):', {k: round(v, 3) for k, v in TARGET.items()})
for h in MS: print(f"manuscript half {h} ({MS[h]['n']} vords): " + ' | '.join(f"{rd} {p['t1']:.3f} {p['t3']:.3f} {p['t10']:.3f} {p['t30']:.3f} bits {p['bits']:.2f} D {p['D']:.3f}" for rd, p in MS[h]['r'].items()))
for k, v in RES.items():
    if v['group'].startswith('period herbal'): print(f"{k[:40]:40s} {v['n']:7d} | " + ' | '.join(f"{rd} {p['t1']:.3f} {p['t3']:.3f} {p['t10']:.3f} {p['t30']:.3f} D {p['D']:.3f} (w{p['windows']})" for rd, p in v['r'].items()))
ctx = [v for v in RES.values() if v['group'] == 'period, not a herbal' and 'W' in v['r']]
for rd in ('W', 'L1', 'L2', 'L3'): ds = [v['r'][rd]['D'] for v in ctx]; print(f"period texts that are not herbals, {len(ctx)} texts with at least one window: reading {rd} D min {min(ds):.3f} median {st.median(ds):.3f} max {max(ds):.3f}; within 0.05: {sum(d <= 0.05 for d in ds)}")
