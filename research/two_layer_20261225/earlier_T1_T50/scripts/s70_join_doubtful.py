"""T9 bounding: do doubtful spaces drive the join link?  ZL3b paragraph loci read directly ('.' certain space, ',' doubtful space).
Treatments: all = every space a break; joined = doubtful spaces are no break; skipped = every space a break but joins across a doubtful space not counted.
Functions of s68_sections.py loaded unchanged.   Usage: python3 -I s70_join_doubtful.py OUTJSON"""
import sys, json, re, collections
OUT = sys.argv[1]
src = open('scripts/s68_sections.py').read().split("\nres = {}\n")[0]; sys.argv = ['s68', '/dev/null', 'none']; ns = {'__name__': 'S'}; exec(compile(src, 's68_head', 'exec'), ns); L, arrays, links, gl = ns['L'], ns['arrays'], ns['links'], ns['gl']
Z = 'ext2/voynich-units/voynich_decipherment_repro_bundle/voynich_calibration_sources/ZL3b.txt'; LOC = re.compile(r'^<(f\w+?)\.(\w+),(.)(\w+)>\s*(.*)$')
def parse(treat):
    pages = collections.OrderedDict(); sep = collections.Counter()
    for raw in open(Z, encoding='utf-8', errors='replace'):
        m = LOC.match(raw.rstrip('\n'))
        if not m or not m.group(4).startswith('P') or not re.match(r'f\d', m.group(1)): continue
        fol, body = m.group(1), m.group(5); body = re.sub(r'<![^>]*>', '', body).replace('<%>', '').replace('<$>', ''); body = re.sub(r'\[([^:\]]*):[^\]]*\]', r'\1', body); body = re.sub(r'\{([^}]*)\}', r'\1', body); body = re.sub(r'@\d+;', '?', body).replace('!', '').replace("'", ''); line = []
        for seg in re.split(r'<[^>]*>', body):                                   # a drawing gap or any other tag: no join across it
            seg = seg.strip().strip('.,')
            if not seg: continue
            if line: line.append('?gap')
            sep[(fol, '.')] += seg.count('.'); sep[(fol, ',')] += seg.count(',')
            if treat == 'all': toks = re.split(r'[.,]+', seg)
            elif treat == 'joined': toks = re.split(r'\.+', seg.replace(',', ''))
            else:
                toks = []
                for grp in re.split(r'\.+', seg):
                    for i, pc in enumerate(grp.split(',')):
                        if i: toks.append('?c')
                        toks.append(pc)
            line += [t if re.fullmatch(r'[a-z]+', t) else ('?c' if t == '?c' else '?x') for t in toks if t]
        if line: pages.setdefault(fol, []).append(line)
    return pages, sep
S = L.sections(); names = [('herbal A', 'herbal A'), ('herbal B', 'herbal B'), ('balneological', 'bathing'), ('recipes', 'stars')]; res = {}
for treat in ('all', 'joined', 'skipped'):
    pages, sep = parse(treat)
    for i, (nm, key) in enumerate(names):
        pg = [v for f, v in pages.items() if S[key](f)]; fs = [f for f in pages if S[key](f)]; D = arrays(pg, gl); k = links(D, 20269600 + i, B=100); dots = sum(sep[(f, '.')] for f in fs); coms = sum(sep[(f, ',')] for f in fs)
        res[f'{nm} | {treat}'] = dict(info=D['info'], doubtful_share=round(coms / max(dots + coms, 1), 4), links={q: k[q]['excess'] for q in k})
        print(f"{nm:14s} {treat:8s} | vords {D['info']['vords']:6d} pages {D['info']['pages']:3d} | doubtful spaces {100 * coms / max(dots + coms, 1):4.1f}% | join {k['join 1']['excess']:+.3f} | place share {k['place share']['excess']:+.3f} | own {k['own 1']['excess']:+.3f} | block 2 {k['block 2']['excess']:+.3f} | depth {k['depth']['excess']:.2f}", flush=True)
json.dump(res, open(OUT, 'w'), indent=1)
