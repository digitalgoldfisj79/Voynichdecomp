"""T-B: grammar-only surrogates from Ed's FORM crib v0.1, with the naive character baseline (registered before running).
Arms: CRIB-1/CRIB-2 = order-1/2 chains over crib pieces; CHAR-1/CHAR-2 = the same over single characters. Tokens are
generated independently. Each arm is fitted on the text it is compared with (self-fitted surrogate).
Usage: python3 -I s18_grammar_surrogates.py vms|known OUTPKL"""
import sys, os, re, json, random, pickle, importlib.util, collections
from multiprocessing import Pool
import numpy as np
MODE, OUT = sys.argv[1], sys.argv[2]; sys.argv = [sys.argv[0], 'phase1', '/dev/null']
spec = importlib.util.spec_from_file_location('s', 'scripts/s12_bundle_shape.py'); s = importlib.util.module_from_spec(spec); spec.loader.exec_module(s)
N = s.NPAIRS
CRIB = ['ch', 'dy', 'ai', 'ok', 'ol', 'che', 'sh', 'in', 'ee', 'aiin', 'ot', 'qok', 'ar', 'al', 'or', 'she', 'ain', 'daiin', 'eey', 'chedy',
        'edy', 'ey', 'qot', 'eedy', 'ody', 'hy', 'ct', 'ck', 'chy', 'chey', 'chol', 'qo']
assert len(CRIB) == 32
BYLEN = sorted(CRIB, key=len, reverse=True)
def seg_crib(w):
    out, i = [], 0
    while i < len(w):
        for p in BYLEN:
            if w.startswith(p, i): out.append(p); i += len(p); break
        else: out.append(w[i]); i += 1
    return out
seg_char = list
def fit(toks, seg, k):
    T = collections.defaultdict(collections.Counter)
    for w in toks:
        u = ['^'] * k + seg(w) + ['$']
        for i in range(k, len(u)): T[tuple(u[i - k:i])][u[i]] += 1
    return {c: (list(d), np.cumsum(np.array(list(d.values()), float) / sum(d.values()))) for c, d in T.items()}
def gen(model, k, n, rng):
    out = []
    while len(out) < n:
        ctx, w = ('^',) * k, []
        while True:
            keys, cum = model[ctx]; x = keys[min(int(np.searchsorted(cum, rng.random())), len(keys) - 1)]
            if x == '$' or len(w) > 40: break
            w.append(x); ctx = ctx[1:] + (x,)
        if w: out.append(''.join(w))
    return out
def score(toks, seed):
    rng = random.Random(seed)
    allp = s.oe_pairs_from_words(toks); b = [allp[i:i + N] for i in range(0, len(allp) - N + 1, N)]
    if len(b) == 1 and len(allp) > N: b.append(allp[-N:])
    return float(np.mean([s.features(x, rng)['XMI'] for x in b])) if b else None
ARMS = {'CRIB-1': (seg_crib, 1), 'CRIB-2': (seg_crib, 2), 'CHAR-1': (seg_char, 1), 'CHAR-2': (seg_char, 2)}
def work(a):
    name, arm, toks, i, seed = a
    seg, k = ARMS[arm]; rng = np.random.default_rng(seed)
    return name, arm, i, score(gen(fit(toks, seg, k), k, len(toks), rng), seed + 7)
def vms_targets():
    d = json.load(open('ext/Voynichdecomp/voynich_transcriptions_slim.json')); sm = json.load(open('work/vms_folio_section.json')); lang = json.load(open('work/zl3b_folio_lang.json'))
    fnum = lambda f: int(re.match(r'f(\d+)', f).group(1)); byn = {}
    for f, sec in sm.items(): byn.setdefault(fnum(f), sec)
    herb = lambda f: (1 <= fnum(f) <= 57 and f != 'f57v') or fnum(f) in (65, 66)
    ph = lambda f: (sm.get(f) or byn.get(fnum(f))) == 'Pharmaceutical'; L = lambda f: lang.get(f, ['?'])[0]
    def tokens(pred):
        out = []
        for f, Ls in d['pages'].items():
            if pred(f):
                for r in Ls.values(): out += [w for w in re.split(r'[ .]+', r.get('t', {}).get('ZLZB', '') or '') if w and re.fullmatch(r'[a-z]+', w)]
        return out
    return {'pharma all': tokens(ph), 'pharma A': tokens(lambda f: ph(f) and L(f) == 'A'), 'herbal A': tokens(lambda f: herb(f) and L(f) == 'A'), 'herbal B': tokens(lambda f: herb(f) and L(f) == 'B')}
def known_texts():
    rd = lambda p: [w for l in open(p) for w in l.split() if w.isalpha()]
    D = 'ext2/voynich-units/data/controls/'
    T = {'Naibbe nathist': rd(D + 'naibbe/greshko_nathist_output_ciphertext.txt'), 'Naibbe caesar': rd(D + 'naibbe/naibbe_caesar_ciphertext_lines.txt'),
         'Timm herbal-tuned s1': rd('work/timm_herbal/herbal_selfcite_seed1.txt'), 'Timm whole-MS s1': rd(D + 'selfcitation/selfcite_seed1.txt'),
         'WORDS Gart': pickle.load(open('work/german_tokens.pkl', 'rb'))['gart'], 'WORDS Latin herbal': pickle.load(open('work/latin_expanded.pkl', 'rb')),
         'WORDS Silvatico+Simon': s.hist_words('silvatico') + s.hist_words('simon')}
    rng = random.Random(20261320); out = {}
    for k, toks in T.items():
        st = rng.randrange(0, len(toks) - 3873 + 1); n = 3873
        # deviation (logged): if the chunk has fewer than 1,500 two-piece words, lengthen it from the same start in 250-token steps
        while len(s.oe_pairs_from_words(toks[st:st + n])) < N + 100 and st + n < len(toks): n += 250
        out[k] = toks[st:st + n]
    return out
if __name__ == '__main__':
    texts = vms_targets() if MODE == 'vms' else known_texts(); reps = 8 if MODE == 'vms' else 6
    res = {k: dict(tokens=len(v), real=score(v, 20261330)) for k, v in texts.items()}
    jobs = [(name, arm, toks, i, 1000 * (ai + 1) + i + 100000 * ti) for ti, (name, toks) in enumerate(texts.items())
            for ai, arm in enumerate(ARMS) if not (name.startswith('WORDS') and arm.startswith('CRIB')) for i in range(reps)]
    with Pool(2) as pool:
        for name, arm, i, x in pool.imap(work, jobs, chunksize=1): res[name].setdefault(arm, []).append(x)
    pickle.dump(res, open(OUT, 'wb'))
    for name, r in res.items():
        print(f"{name:24s} tokens {r['tokens']:5d} real {r['real'] if r['real'] is None else round(r['real'], 3)}", flush=True)
        if r['real'] is None: continue
        for arm in ARMS:
            if arm in r:
                v = [x for x in r[arm] if x is not None]
                if len(v) < 3: print(f"    {arm}: only {len(v)} scored streams"); continue
                m, sd = np.mean(v), np.std(v, ddof=1); ratio = (r['real'] - m) / sd
                read = 'GRAMMAR SUFFICES' if abs(ratio) < 2 else ('EXCESS OVER GRAMMAR' if ratio >= 2 else 'DEFICIT')
                print(f"    {arm}: n {len(v)} (None {len(r[arm]) - len(v)}) mean {m:.3f} sd {sd:.3f} range [{min(v):.3f}, {max(v):.3f}]  real-minus-surrogate {r['real'] - m:+.3f} ratio {ratio:+.2f}  {read}", flush=True)
    pickle.dump(res, open(OUT, 'wb'))
