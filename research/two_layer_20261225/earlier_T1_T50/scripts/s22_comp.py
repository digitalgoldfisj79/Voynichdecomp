"""COMP (whole-word combination beyond local spelling) and MARGIN (outer-margin asymmetry). Registered before running.
Usage: python3 -I s22_comp.py OUTPKL"""
import sys, os, re, json, random, pickle, collections, importlib.util
import numpy as np
OUT = sys.argv[1]; sys.argv = [sys.argv[0], 'vms', '/dev/null']
spec = importlib.util.spec_from_file_location('g', 'scripts/s18_grammar_surrogates.py'); g = importlib.util.module_from_spec(spec); spec.loader.exec_module(g)
s = g.s
d = json.load(open('ext/Voynichdecomp/voynich_transcriptions_slim.json')); sm = json.load(open('work/vms_folio_section.json')); lang = json.load(open('work/zl3b_folio_lang.json'))
fnum = lambda f: int(re.match(r'f(\d+)', f).group(1)); byn = {}
for f, sec in sm.items(): byn.setdefault(fnum(f), sec)
herb = lambda f: (1 <= fnum(f) <= 57 and f != 'f57v') or fnum(f) in (65, 66)
def toks(pred, tr='ZLZB'):
    out = []
    for f, Ls in d['pages'].items():
        if pred(f):
            for r in Ls.values(): out += [w for w in re.split(r'[ .,]+', r.get('t', {}).get(tr, '') or '') if w and re.fullmatch(r'[a-z]+', w)]
    return out
A = lambda f: herb(f) and lang.get(f, ['?'])[0] == 'A'
rd = lambda p: [w for l in open(p) for w in l.split() if w.isalpha()]
rng = random.Random(20261380)
def cut(t, n=7178):
    st = rng.randrange(0, len(t) - n + 1); return t[st:st + n]
texts = {'KNOWN Gart 1487 (German)': cut(pickle.load(open('work/german_tokens.pkl', 'rb'))['gart']), 'KNOWN Latin herbal': cut(pickle.load(open('work/latin_expanded.pkl', 'rb'))),
         'KNOWN Silvatico+Simon': cut(s.hist_words('silvatico') + s.hist_words('simon')), 'KNOWN Naibbe nathist': cut(rd('ext2/voynich-units/data/controls/naibbe/greshko_nathist_output_ciphertext.txt')),
         'KNOWN Timm herbal-tuned s1': cut(rd('work/timm_herbal/herbal_selfcite_seed1.txt')),
         'VMS herbal A (ZL)': toks(A), 'VMS herbal A (TTLI word division)': toks(A, 'TTLI'), 'VMS herbal B (ZL)': toks(lambda f: herb(f) and lang.get(f, ['?'])[0] == 'B'),
         'VMS pharma (ZL)': toks(lambda f: (sm.get(f) or byn.get(fnum(f))) == 'Pharmaceutical')}
def S(rest, top, minlen):
    T = {t for t in top if len(t) >= minlen}; hit = 0; memo = {}
    for w in rest:
        if w not in memo: memo[w] = any(w[:i] in T and w[i:] in T for i in range(minlen, len(w) - minlen + 1))
        hit += memo[w]
    return hit / max(1, len(rest))
res = {}
for name, t in texts.items():
    c = collections.Counter(t); top = [w for w, _ in sorted(c.items(), key=lambda x: (-x[1], x[0]))[:104]]; ts = set(top); rest = [w for w in t if w not in ts]
    model = g.fit(t, list, 2); nrng = np.random.default_rng(20261390); out = {}
    for label, ml in (('2+ glyph parts', 2), ('any parts', 1)):
        real = S(rest, top, ml); sims = []
        for _ in range(30):
            pool = []
            while len(pool) < len(rest): pool += [w for w in g.gen(model, 2, 2 * len(rest), nrng) if w not in ts]
            sims.append(S(pool[:len(rest)], top, ml))
        out[label] = dict(real=real, mean=float(np.mean(sims)), sd=float(np.std(sims, ddof=1)))
    res[name] = dict(tokens=len(t), top_share=1 - len(rest) / len(t), rest=len(rest), **out)
    print(f"{name:34s} tokens {len(t):5d} top-104 share {1 - len(rest) / len(t):.3f} | " + ' | '.join(f"{k}: real {v['real']:.3f} null {v['mean']:.3f} ({v['sd']:.4f}) ratio {(v['real'] - v['mean']) / v['sd']:+.1f}" for k, v in out.items()), flush=True)
# ---- MARGIN ----
def lines(f):
    out = []
    for r in d['pages'][f].values():
        if not str(r.get('u', '')).lstrip('@+=*').startswith('P'): continue
        w = [x for x in re.split(r'[ .]+', r.get('t', {}).get('ZLZB', '') or '') if x and re.fullmatch(r'[a-z]+', x)]
        if len(w) >= 5: out.append(w)
    return out
pages = {f: lines(f) for f in d['pages'] if herb(f) and re.fullmatch(r'f\d+[rv]\d*', f)}
pages = {f: L for f, L in pages.items() if L}
side = {f: re.match(r'f\d+([rv])', f).group(1) for f in pages}
def jsd(a, b):
    K = sorted(set(a) | set(b)); p = np.array([a.get(k, 0) for k in K], float); q = np.array([b.get(k, 0) for k in K], float); p /= p.sum(); q /= q.sum(); m = (p + q) / 2
    kl = lambda x, y: float(np.sum(x[x > 0] * np.log2(x[x > 0] / y[x > 0]))); return 0.5 * kl(p, m) + 0.5 * kl(q, m)
def stat(sd):
    J = {}
    for sdn in 'rv':
        fs = collections.Counter(); fo = collections.Counter(); ls = collections.Counter(); lo = collections.Counter()
        for f, L in pages.items():
            if sd[f] != sdn: continue
            for w in L:
                fs[w[0][0]] += 1; ls[w[-1][-1]] += 1
                for x in w[1:]: fo[x[0]] += 1
                for x in w[:-1]: lo[x[-1]] += 1
        J[sdn] = (jsd(fs, fo), jsd(ls, lo))
    return (J['v'][0] - J['r'][0]) + (J['r'][1] - J['v'][1]), J
obs, J = stat(side); fl = list(pages); prng = random.Random(20261400); null = []
for _ in range(2000):
    lab = [side[f] for f in fl]; prng.shuffle(lab); null.append(stat(dict(zip(fl, lab)))[0])
res['MARGIN'] = dict(obs=obs, J=J, null_mean=float(np.mean(null)), null_sd=float(np.std(null, ddof=1)), pages=len(pages), rectos=sum(v == 'r' for v in side.values()), lines=sum(len(L) for L in pages.values()))
print(f"MARGIN pages {len(pages)} (rectos {res['MARGIN']['rectos']}) lines {res['MARGIN']['lines']}  J_start r/v {J['r'][0]:.4f}/{J['v'][0]:.4f}  J_end r/v {J['r'][1]:.4f}/{J['v'][1]:.4f}  A {obs:+.4f} null {np.mean(null):+.4f} ({np.std(null, ddof=1):.4f}) ratio {(obs - np.mean(null)) / np.std(null, ddof=1):+.2f}")
pickle.dump(res, open(OUT, 'wb'))
