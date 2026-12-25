"""T28 bound: the same counts on the scribes' own signs (long and round s, v and u, capitals, abbreviation strokes and superscripts all kept apart), for the German manuscripts of the prose and verse groups.  Usage: python3 -I s166_raw_signs.py"""
import os, sys, json, pickle, unicodedata, statistics as st, numpy as np
from concurrent.futures import ProcessPoolExecutor
os.chdir('/home/claude'); src = open('scripts/s160_broken.py').read().split("if __name__")[0]; ns = {}; exec(compile(src.replace("clean = ns['clean']", "clean = (lambda w: w if any(c.isalpha() for c in w) else '')"), 's160', 'exec'), ns)
src2 = open('scripts/s161_bounds.py').read().split("LINEGROUPS =")[0]; n2 = {}; exec(compile(src2, 's161', 'exec'), n2); enc, place = n2['enc'], n2['place']
PUN = set('./·,;:¶!?|∙•⸿=-¬()[]{}⟨⟩\'"*+')
def signs(w):
    out = []
    for c in w:
        if c in PUN or c.isspace(): continue
        if unicodedata.combining(c) and out: out[-1] += c
        else: out.append(c)
    return out or ['?']
def job(k):
    _, bl = ns['one'](k); L = [l for b in bl for l in b if l]; ln = np.array([len(l) for l in L], dtype=np.int32); f, Kf = enc(L, lambda w: signs(w)[0]); z, Kz = enc(L, lambda w: signs(w)[-1])
    return k, Kf, Kz, place(f, Kf, ln, 0, 400, 1)['e'], place(z, Kz, ln, 0, 400, 2)['e'], place(f, Kf, ln, 3, 100, 3)['e'], place(z, Kz, ln, 4, 100, 4)['e']
if __name__ == '__main__':
    R = json.load(open('work/T28_bounds.json')); h = [o for o in R if o['group'] == 'HERBAL A'][0]; H = [h['slope']['e'], h['slope last']['e'], h['line start']['e'], h['line end']['e']]; OUT = {}
    for g in ('prose', 'verse by the line'):
        ks = [o['text'] for o in R if o['group'] == g and o['corpus'] in ('ReF', 'ReM')]
        with ProcessPoolExecutor(2) as ex: X = list(ex.map(job, ks, chunksize=2))
        OUT[g] = X; print(f'{g}: {len(X)} manuscripts, about {st.median(x[1] for x in X):.0f} first signs and {st.median(x[2] for x in X):.0f} last signs each')
        for j, nm in enumerate(('slope, first sign', 'slope, last sign', 'line start, first sign', 'line end, last sign')): v = [x[3 + j] for x in X]; print(f'   {nm:24s} median {st.median(v):+.4f}  range {min(v):+.4f} to {max(v):+.4f}  herbal A {H[j]:+.4f}, reached by {sum(a >= H[j] for a in v)}')
    json.dump(OUT, open('work/T28_raw.json', 'w'))
