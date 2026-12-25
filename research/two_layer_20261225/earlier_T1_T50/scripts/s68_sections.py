"""T9: the four links by section (herbal A, herbal B, balneological, recipes) on glyph units, with jackknife standard errors over five page groups,
and the same code on the period texts (characters) and the two tuned generators.   Usage: python3 -I s68_sections.py OUTJSON vms|ref"""
import sys, json, re, math
OUT, WHAT = sys.argv[1], sys.argv[2]
src = open('scripts/s60_yardstick.py').read().split("\ndef arrays(")[0]; sys.argv = ['s60', '/dev/null']; ns = {'__name__': 'Y'}; exec(compile(src, 's60_head', 'exec'), ns)
np, L, ref, macer, cl = ns['np'], ns['L'], ns['ref'], ns['macer'], ns['cl']; UNIT = re.compile(r'c[ktpf]h|ch|sh|[a-z]'); gl = lambda w: tuple(UNIT.findall(w))
def arrays(pages, split):
    rows, ids = [], [dict() for _ in range(4)]; bid = -1; nl = 0
    for pi, p in enumerate(pages):
        counts = [sum(1 for w in ln if w and not w.startswith('?')) for ln in p]; tot = sum(counts); done = acc = 0; bid += 1
        for ln, c in zip(p, counts):
            if acc >= 80 and tot - done >= 40: bid += 1; acc = 0
            acc += c; done += c; n = len(ln); prev = -1; nl += 1
            for j, w in enumerate(ln):
                if not w or w.startswith('?'): prev = -1; continue
                u = split(w)
                if not u: prev = -1; continue
                f = (u[:1], u[:2], u[-1:], u[-2:]); rows.append([pi, 3 if n == 1 else 0 if j == 0 else 1 if j == n - 1 else 2, prev, len(u), bid] + [ids[s].setdefault(f[s], len(ids[s])) for s in range(4)]); prev = len(rows) - 1
    A = np.array(rows, dtype=np.int64)
    return dict(page=A[:, 0], place=A[:, 1], prev=A[:, 2], len=A[:, 3], blk=A[:, 4], X=A[:, 5:], info=dict(vords=int(len(A)), lines=nl, pages=len(pages), blocks=int(bid + 1), vords_per_line=round(len(A) / nl, 2), vords_per_block=round(len(A) / (bid + 1), 1)))
def ent(a): c = np.unique(a, return_counts=True)[1] / len(a); return -float((c * np.log2(c)).sum())
def mi(a, b): return ent(a) + ent(b) - ent(a * (int(b.max()) + 1) + b)
def within(x, g, rng):
    o1 = np.lexsort((np.arange(len(x)), g)); o2 = np.lexsort((rng.random(len(x)), g)); y = np.empty_like(x); y[o1] = x[o2]; return y
def links(D, seed, B=200):
    rng = np.random.default_rng(seed); page, place, prev, ln, blk = D['page'], D['place'], D['prev'], D['len'], D['blk']; f1, f2, l1, l2 = (D['X'][:, i] for i in range(4)); idx = np.where(prev >= 0)[0]; pi = prev[idx]; gp = page * 4 + place; out = {}
    def cell(r, nl): m = float(np.mean(nl)); sd = float(np.std(nl, ddof=1)); return dict(excess=round(r - m, 5), z=round((r - m) / sd, 1) if sd > 0 else 0.0)
    out['place'] = cell(mi(f1, place), [mi(within(f1, page, rng), place) for _ in range(B)]); out['place share'] = dict(excess=round(out['place']['excess'] / ent(place), 5), z=out['place']['z'])
    for nm, x, y in (('block 1', f1, blk), ('block 2', f2, blk), ('page 1', f1, page), ('page 2', f2, page)): out[nm] = cell(mi(x, y), [mi(rng.permutation(x), y) for _ in range(B)])
    for nm, x, y in (('join 1', f1, l1), ('join 2', f2, l2)):
        nl = []
        for _ in range(B): s = within(x, gp, rng); nl.append(mi(s[idx], y[pi]))
        out[nm] = cell(mi(x[idx], y[pi]), nl)
    for nm, x, y, m in (('own 1', f1, l1, 2), ('own 2', f2, l2, 4)): s = ln >= m; out[nm] = cell(mi(x[s], y[s]), [mi(within(x[s], gp[s], rng), y[s]) for _ in range(B)])
    out['depth'] = dict(excess=round(out['join 2']['excess'] / out['join 1']['excess'], 3) if out['join 1']['excess'] > 0.01 else float('nan'), z=0.0); out['H place'] = dict(excess=round(ent(place), 4), z=0.0); out['H first'] = dict(excess=round(ent(f1), 4), z=0.0)
    return out
res = {}
if WHAT == 'vms':
    S = L.sections(); names = [('herbal A', 'herbal A'), ('herbal B', 'herbal B'), ('balneological', 'bathing'), ('recipes', 'stars')]
    for i, (nm, key) in enumerate(names):
        pages = L.vms_pages(S[key]); D = arrays(pages, gl); full = links(D, 20269100 + i); jk = [links(arrays([p for j, p in enumerate(pages) if j % 5 != g], gl), 20269200 + 10 * i + g, B=100) for g in range(5)]; se = {}
        for k in full:
            v = [x[k]['excess'] for x in jk]; mu = sum(v) / 5; se[k] = round(math.sqrt(4 / 5 * sum((a - mu) ** 2 for a in v)), 5)
        res[nm] = dict(info=D['info'], links=full, se=se); print(nm, D['info'], '| ' + ' | '.join(f"{k} {full[k]['excess']:+.3f} (se {se[k]:.3f})" for k in ('join 1', 'place', 'place share', 'own 1', 'block 2', 'depth')), flush=True)
else:
    T = [('Buch der Natur', lambda: ref('F001'), cl), ('Ulmer Wundarznei', lambda: ref('F120'), cl), ('Iatromathematisches Hausbuch', lambda: ref('F116'), cl), ('Macer, Georgenberg Hs. 150', macer, cl)]
    T += [(f'generator herbal seed {k}', (lambda k=k: L.ts_pages(f'work/timm_herbal/herbal_selfcite_seed{k}.txt', True)[0]), gl) for k in (1, 2, 3, 4, 5)] + [(f'generator balneological seed {k}', (lambda k=k: L.ts_pages(f'work/timm_bathing/bathing_selfcite_seed{k}.txt', True)[0]), gl) for k in (1, 2, 3, 4, 5, 6)]
    for i, (nm, get, sp) in enumerate(T):
        D = arrays(get(), sp); full = links(D, 20269400 + i); res[nm] = dict(info=D['info'], links=full); print(nm, D['info'], '| ' + ' | '.join(f"{k} {full[k]['excess']:+.3f}" for k in ('join 1', 'place', 'place share', 'own 1', 'block 2', 'depth')), flush=True)
json.dump(res, open(OUT, 'w'), indent=1, ensure_ascii=False)
