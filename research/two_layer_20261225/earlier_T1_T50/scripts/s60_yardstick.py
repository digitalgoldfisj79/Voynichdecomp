"""T8-D: period yardstick for the four links, plain characters only (first 1, first 2, last 1, last 2).
Texts: herbal A; self-citation generator seeds 1-5; ReF F001 Buch der Natur, F120 Ulmer Wundarznei, F116 Iatromathematisches Hausbuch
(diplomatic lines; pages = blocks of 13 lines); Macer in Georgenberg Hs. 150 (Latin verse herbal, own pages).  Each period text is cut at the
first whole page reaching 7,178 words.  Links: place in line; page; first k after the previous word's last k; the word's own first k against
its own last k.  Same shuffles as s58_naive.py.     Usage: python3 -I s60_yardstick.py OUTJSON"""
import sys, json, re, pickle, unicodedata, importlib.util
import numpy as np
OUT = sys.argv[1]; sys.argv = [sys.argv[0], 'none', '/dev/null', '400']
def load(name, path): spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
L = load('L', 'scripts/s26_order_ladder.py'); G = load('G', 'scripts/german_norm.py')
def cl(w):
    out = []
    for ch in unicodedata.normalize('NFC', w):
        if unicodedata.combining(ch) and out: out[-1] += ch
        else: out.append(ch)
    return tuple(out)
JUNK = {'marg', 'red', 'left', 'right', 'black', 'col', 'top', 'bottom', 'line', 'lines', 'interlinear', 'above', 'below', 'blue', 'erased', 'cancelled'}
def lat_words(s):
    s = re.sub(r'\|[^|]*\|', ' ', s); s = re.sub(r'\([^)]*\)', ' ', s); s = re.sub(r'\[\?\]|[\[\]?]', '', s).replace('...', ' '); s = re.sub(r'^\d+\s+', '', s); ws = []
    for w in re.split(r"[\s·,.;:!\"“”/=+]+", s):
        w = w.strip("'’-—–*").lower()
        if w and w not in JUNK and re.search(r'[a-zꝰꝫꝝꝑꝓꝯ⁊]', w) and not re.search(r'\d', w): ws.append(w)
    return ws
def cut(pages, n=7178):
    out, t = [], 0
    for p in pages:
        p = [ln for ln in p if ln]
        if not p: continue
        out.append(p); t += sum(len(ln) for ln in p)
        if t >= n: break
    return out
REF = pickle.load(open('work/ref1350_1500_docs.pkl', 'rb'))
def ref(doc_id):
    d = next(d for d in REF if d['id'] == doc_id); lines = []
    for l in d['lines']:
        ws = [G.norm_de(w.replace('\u035b', 'er')) for w in l]; ws = [w for w in ws if w and re.search(r'[aeiouy]', w)]
        if ws: lines.append(ws)
    return cut([lines[i:i + 13] for i in range(0, len(lines), 13)])
def macer():
    P = pickle.load(open('work/s2_latin.pkl', 'rb'))['pages']; return cut([[lat_words(s) for s in P[f]] for f in sorted(P, key=lambda f: (int(f[:3]), f[3:]))])
def arrays(pages):
    rows, ids = [], [dict() for _ in range(4)]; tot = ok = 0
    for pi, p in enumerate(pages):
        for ln in p:
            n = len(ln); prev = -1
            for j, w in enumerate(ln):
                tot += 1
                if w.startswith('?') or not w: prev = -1; continue
                c = cl(w); ok += 1; f = (c[:1], c[:2], c[-1:], c[-2:]); rows.append([pi, 3 if n == 1 else 0 if j == 0 else 1 if j == n - 1 else 2, prev, len(c)] + [ids[s].setdefault(f[s], len(ids[s])) for s in range(4)]); prev = len(rows) - 1
    A = np.array(rows, dtype=np.int64); nl = sum(len(p) for p in pages)
    return dict(page=A[:, 0], place=A[:, 1], prev=A[:, 2], len=A[:, 3], X=A[:, 4:], info=dict(words=int(ok), lines=int(nl), pages=len(pages), words_per_line=round(ok / nl, 2), mean_length=round(float(A[:, 3].mean()), 2)))
def ent(a): c = np.unique(a, return_counts=True)[1] / len(a); return -float((c * np.log2(c)).sum())
def mi(a, b): return ent(a) + ent(b) - ent(a * (int(b.max()) + 1) + b)
def within(x, g, rng):
    o1 = np.lexsort((np.arange(len(x)), g)); o2 = np.lexsort((rng.random(len(x)), g)); y = np.empty_like(x); y[o1] = x[o2]; return y
def table(D, seed, B=200):
    rng = np.random.default_rng(seed); page, place, prev, X, ln = D['page'], D['place'], D['prev'], D['X'], D['len']; idx = np.where(prev >= 0)[0]; pi = prev[idx]; gp = page * 4 + place; out = {}
    cell = lambda r, nl: dict(bits=round(r, 4), excess=round(r - float(np.mean(nl)), 4), z=round((r - float(np.mean(nl))) / float(np.std(nl, ddof=1)), 1))
    F = dict(zip(('first 1', 'first 2', 'last 1', 'last 2'), (X[:, i] for i in range(4))))
    for nm, x in F.items(): out[nm] = {'entropy': round(ent(x), 3), 'place in line': cell(mi(x, place), [mi(within(x, page, rng), place) for _ in range(B)]), 'page': cell(mi(x, page), [mi(rng.permutation(x), page) for _ in range(B)])}
    for a, b, m in (('first 1', 'last 1', 2), ('first 2', 'last 2', 4)):
        xa, xb = F[a], F[b]; nl = []
        for _ in range(B): y = within(xa, gp, rng); nl.append(mi(y[idx], xb[pi]))
        out[a]['after the word before'] = cell(mi(xa[idx], xb[pi]), nl); s = ln >= m; xs, ys, gs = xa[s], xb[s], gp[s]
        out[a]['own word'] = cell(mi(xs, ys), [mi(within(xs, gs, rng), ys) for _ in range(B)]); out[a]['own word']['n'] = int(s.sum())
    return out
TEXTS = [('herbal A', lambda: L.vms_pages(L.sections()['herbal A']))] + [(f'generator seed {k}', (lambda k=k: L.ts_pages(f'work/timm_herbal/herbal_selfcite_seed{k}.txt', True)[0])) for k in (1, 2, 3, 4, 5)] + \
        [('Buch der Natur (German prose, 14th c.)', lambda: ref('F001')), ('Ulmer Wundarznei (German prose, 15th c.)', lambda: ref('F120')), ('Iatromathematisches Hausbuch (German prose, 15th c.)', lambda: ref('F116')), ('Macer, Georgenberg Hs. 150 (Latin verse herbal)', macer)]
res = {}
for i, (name, get) in enumerate(TEXTS):
    pages = get(); D = arrays(pages); t = table(D, 20268700 + i); res[name] = dict(info=D['info'], table=t, sample=[' '.join(ln) for ln in pages[0][:3]])
    f1, f2 = t['first 1'], t['first 2']
    print(f"{name[:46]:46s} | words {D['info']['words']:5d} pages {D['info']['pages']:3d} w/line {D['info']['words_per_line']:5.2f} | first1: place {f1['place in line']['excess']:+.3f} page {f1['page']['excess']:+.3f} after-before {f1['after the word before']['excess']:+.3f} (z {f1['after the word before']['z']:+.0f}) own {f1['own word']['excess']:+.3f} | first2: place {f2['place in line']['excess']:+.3f} page {f2['page']['excess']:+.3f} after-before {f2['after the word before']['excess']:+.3f} own {f2['own word']['excess']:+.3f}", flush=True)
json.dump(res, open(OUT, 'w'), ensure_ascii=False, indent=1)
for name in list(res)[6:]: print(name, '|', res[name]['sample'])
