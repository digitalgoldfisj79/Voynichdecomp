"""T10: the four links by hand.  ZL3b paragraph loci read directly; hand ($H), Currier language ($L) and illustration type ($I) from the page headers.
Link code of s68_sections.py loaded unchanged; glyph units.  Main treatment: every space a break.  The join is also computed with joins across
doubtful spaces (',') not counted.  Jackknife SE over up to five interleaved page groups.     Usage: python3 -I s71_by_hand.py OUTJSON 0|1"""
import sys, json, re, math, collections
OUT, PART = sys.argv[1], int(sys.argv[2])
src = open('scripts/s68_sections.py').read().split("\nres = {}\n")[0]; sys.argv = ['s68', '/dev/null', 'none']; ns = {'__name__': 'S'}; exec(compile(src, 's68_head', 'exec'), ns)
np, arrays, links, gl, mi, within = (ns[k] for k in ('np', 'arrays', 'links', 'gl', 'mi', 'within'))
Z = 'ext2/voynich-units/voynich_decipherment_repro_bundle/voynich_calibration_sources/ZL3b.txt'; LOC = re.compile(r'^<(f\w+?)\.(\w+),(.)(\w+)>\s*(.*)$'); HDR = re.compile(r'^<(f\w+)>\s+<!\s*(.*?)>')
def parse(treat):
    pages = collections.OrderedDict(); hdr = {}
    for raw in open(Z, encoding='utf-8', errors='replace'):
        h = HDR.match(raw)
        if h: hdr[h.group(1)] = dict(x.split('=', 1) for x in h.group(2).split() if '=' in x); continue
        m = LOC.match(raw.rstrip('\n'))
        if not m or not m.group(4).startswith('P'): continue
        fol, body = m.group(1), m.group(5); body = re.sub(r'<![^>]*>', '', body).replace('<%>', '').replace('<$>', ''); body = re.sub(r'\[([^:\]]*):[^\]]*\]', r'\1', body); body = re.sub(r'\{([^}]*)\}', r'\1', body); body = re.sub(r'@\d+;', '?', body).replace('!', '').replace("'", ''); line = []
        for seg in re.split(r'<[^>]*>', body):
            seg = seg.strip().strip('.,')
            if not seg: continue
            if line: line.append('?gap')
            if treat == 'all': toks = re.split(r'[.,]+', seg)
            else:
                toks = []
                for grp in re.split(r'\.+', seg):
                    for i, pc in enumerate(grp.split(',')):
                        if i: toks.append('?c')
                        toks.append(pc)
            line += [t if re.fullmatch(r'[a-z]+', t) else '?x' for t in toks if t]
        if line: pages.setdefault(fol, []).append(line)
    return pages, hdr
def joins(D, seed, B):
    rng = np.random.default_rng(seed); page, place, prev = D['page'], D['place'], D['prev']; f1, f2, l1, l2 = (D['X'][:, i] for i in range(4)); idx = np.where(prev >= 0)[0]; pi = prev[idx]; gp = page * 4 + place; out = {}
    for nm, x, y in (('join 1', f1, l1), ('join 2', f2, l2)):
        nl = []
        for _ in range(B): s = within(x, gp, rng); nl.append(mi(s[idx], y[pi]))
        out[nm] = mi(x[idx], y[pi]) - float(np.mean(nl))
    out['depth'] = out['join 2'] / out['join 1'] if out['join 1'] > 0.01 else float('nan'); out['pairs'] = int(len(idx)); return out
def jk(vals, G): mu = sum(vals) / G; return math.sqrt((G - 1) / G * sum((a - mu) ** 2 for a in vals))
CELLS = [('hand 1 · herbal A', dict(H='1', L='A', I='H')), ('hand 1 · pharma A', dict(H='1', L='A', I='P')), ('hand 2 · herbal B', dict(H='2', L='B', I='H')), ('hand 2 · balneological', dict(H='2', L='B', I='B')), ('hand 3 · herbal B', dict(H='3', L='B', I='H')), ('hand 3 · recipes', dict(H='3', L='B', I='S')), ('hand 5 · herbal B', dict(H='5', L='B', I='H')),
         ('hand 1 · all A', dict(H='1', L='A')), ('hand 2 · all B', dict(H='2', L='B')), ('hand 3 · all B', dict(H='3', L='B')), ('hand 5 · all B', dict(H='5', L='B')), ('hand 4 · all', dict(H='4'))]
PA, hdr = parse('all'); PS, _ = parse('skipped'); res = {}
for ci, (nm, want) in enumerate(CELLS):
    if ci % 2 != PART: continue
    fs = [f for f in PA if all(hdr.get(f, {}).get('$' + k) == v for k, v in want.items())]
    if not fs: continue
    pa = [PA[f] for f in fs]; ps = [PS[f] for f in fs]; D = arrays(pa, gl)
    if D['info']['vords'] < 1000 and nm.startswith('hand 4'): res[nm] = dict(info=D['info'], skipped='under 1,000 vords of paragraph text'); print(nm, D['info'], 'not run', flush=True); continue
    full = links(D, 20269700 + ci); js = joins(arrays(ps, gl), 20269800 + ci, 200); G = min(5, len(fs)); a = []; b = []
    for g in range(G):
        keep = [j for j in range(len(fs)) if j % G != g]; a.append(links(arrays([pa[j] for j in keep], gl), 20269900 + 10 * ci + g, B=100)); b.append(joins(arrays([ps[j] for j in keep], gl), 20270100 + 10 * ci + g, 100))
    se = {k: round(jk([x[k]['excess'] for x in a], G), 5) for k in full}; ses = {k: round(jk([x[k] for x in b], G), 5) for k in ('join 1', 'join 2', 'depth')}
    res[nm] = dict(info=D['info'], folios=fs, links={k: full[k]['excess'] for k in full}, z={k: full[k]['z'] for k in full}, se=se, join_skipped={k: round(js[k], 5) for k in js}, se_skipped=ses, groups=G)
    print(f"{nm:24s} pages {len(fs):3d} vords {D['info']['vords']:6d} | join {full['join 1']['excess']:+.3f} ({se['join 1']:.3f}) | join, doubtful left out {js['join 1']:+.3f} ({ses['join 1']:.3f}) | place share {full['place share']['excess']:+.3f} ({se['place share']:.3f}) | own {full['own 1']['excess']:+.3f} ({se['own 1']:.3f}) | block 2 {full['block 2']['excess']:+.3f} ({se['block 2']:.3f}) | depth {js['depth']:.2f} ({ses['depth']:.2f})", flush=True)
json.dump(res, open(OUT, 'w'), indent=1)
