"""CONTRAST: bounding test for 'Voynich keeps no extra opening->ending link over a CHAR-2 stand-in; cipher, generator, words do'.
Resumable (jsonl). Usage: python3 -I s21_contrast.py known|vms OUTPREFIX"""
import sys, os, re, json, random, pickle, collections, importlib.util
from multiprocessing import Pool
import numpy as np
MODE, OUTP = sys.argv[1], sys.argv[2]; sys.argv = [sys.argv[0], 'vms', '/dev/null']
spec = importlib.util.spec_from_file_location('g', 'scripts/s18_grammar_surrogates.py'); g = importlib.util.module_from_spec(spec); spec.loader.exec_module(g)
s = g.s; N = g.N
def chunks_known():
    rd = lambda p: [w for l in open(p) for w in l.split() if w.isalpha()]
    D = 'ext2/voynich-units/data/controls/'
    src = [('Naibbe', 'nathist', rd(D + 'naibbe/greshko_nathist_output_ciphertext.txt'), 4), ('Naibbe', 'caesar', rd(D + 'naibbe/naibbe_caesar_ciphertext_lines.txt'), 4)]
    src += [('Timm', f'herbal-tuned s{k}', rd(f'work/timm_herbal/herbal_selfcite_seed{k}.txt'), 1) for k in (2, 3, 4, 5)]
    src += [('Timm', f'whole-MS s{k}', rd(D + f'selfcitation/selfcite_seed{k}.txt'), 2) for k in (2, 3)]
    src += [('Words', 'Gart', pickle.load(open('work/german_tokens.pkl', 'rb'))['gart'], 4), ('Words', 'Latin herbal', pickle.load(open('work/latin_expanded.pkl', 'rb')), 4),
            ('Words', 'Silvatico+Simon', s.hist_words('silvatico') + s.hist_words('simon'), 4)]
    rng = random.Random(20261360); out = []
    for fam, name, toks, k in src:
        for i in range(k):
            st = rng.randrange(0, len(toks) - 3873 + 1); n = 3873
            while len(s.oe_pairs_from_words(toks[st:st + n])) < N + 100 and st + n < len(toks): n += 250
            out.append((fam, f'{name} #{i + 1}', toks[st:st + n]))
    return out
def chunks_vms():
    d = json.load(open('ext/Voynichdecomp/voynich_transcriptions_slim.json')); sm = json.load(open('work/vms_folio_section.json')); lang = json.load(open('work/zl3b_folio_lang.json'))
    fnum = lambda f: int(re.match(r'f(\d+)', f).group(1)); byn = {}
    for f, sec in sm.items(): byn.setdefault(fnum(f), sec)
    herb = lambda f: (1 <= fnum(f) <= 57 and f != 'f57v') or fnum(f) in (65, 66); sec = lambda f: sm.get(f) or byn.get(fnum(f))
    def tokens(pred):
        out = []
        for f, Ls in d['pages'].items():
            if pred(f):
                for r in Ls.values(): out += [w for w in re.split(r'[ .]+', r.get('t', {}).get('ZLZB', '') or '') if w and re.fullmatch(r'[a-z]+', w)]
        return out
    hA = tokens(lambda f: herb(f) and lang.get(f, ['?'])[0] == 'A'); ba = tokens(lambda f: sec(f) == 'Balneological'); st = tokens(lambda f: sec(f) == 'Stars')
    out = []
    for name, toks, k in (('herbal A', hA, 2), ('bathing', ba, 2), ('stars', st, 3)):
        m = len(toks) // k
        for i in range(k): out.append(('Voynich', f'{name} part {i + 1}/{k}', toks[i * m:(i + 1) * m]))
    return out
def job(a):
    fam, name, toks, idx = a
    r = dict(family=fam, name=name, tokens=len(toks), real=g.score(toks, 20261370 + idx))
    arms = ['CHAR-2'] + (['CRIB-1'] if fam != 'Words' else [])
    for ai, arm in enumerate(arms):
        seg, k = g.ARMS[arm]; model = g.fit(toks, seg, k)
        r[arm] = [g.score(g.gen(model, k, len(toks), np.random.default_rng(900000 + 1000 * idx + 100 * ai + j)), 800000 + 1000 * idx + 100 * ai + j) for j in range(6)]
    return r
if __name__ == '__main__':
    ch = chunks_known() if MODE == 'known' else chunks_vms(); done = set()
    if os.path.exists(OUTP + '.jsonl'): done = {json.loads(l)['name'] for l in open(OUTP + '.jsonl')}
    jobs = [(fam, name, toks, i) for i, (fam, name, toks) in enumerate(ch) if name not in done]
    print(MODE, 'chunks', len(ch), 'to run', len(jobs), flush=True)
    with Pool(2) as pool, open(OUTP + '.jsonl', 'a') as fh:
        for r in pool.imap_unordered(job, jobs, chunksize=1):
            fh.write(json.dumps(r) + '\n'); fh.flush()
            msg = f"{r['family']:8s} {r['name']:24s} tokens {r['tokens']} real {r['real'] if r['real'] is None else round(r['real'], 3)}"
            for arm in ('CHAR-2', 'CRIB-1'):
                v = [x for x in r.get(arm, []) if x is not None]
                if r['real'] is not None and len(v) >= 3: msg += f" | {arm} sur {np.mean(v):.3f} ({np.std(v, ddof=1):.3f}) excess {r['real'] - np.mean(v):+.3f} ratio {(r['real'] - np.mean(v)) / np.std(v, ddof=1):+.2f}"
            print(msg, flush=True)
