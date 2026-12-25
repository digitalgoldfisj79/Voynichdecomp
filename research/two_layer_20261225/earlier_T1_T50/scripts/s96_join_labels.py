"""T15 step 1: join labels for every measured break.  NO WIDTH IS READ HERE.
For a break between vords A and B (as the box source reads them; glyph units):
  J      = the unit sequence A+B is a whole vord in ZL3b on another leaf (plain and doubtful breaks both count as breaks, so the joined form must be clean)
  Jrev   = B+A is a whole vord on another leaf (reversed-order placebo)
  Jbox   = A+B is a whole word of the box source on another leaf;  JB = J counting language-B pages only
  joined / split = tokens of A+B as one vord / of A then B as neighbours, on other leaves (ZL3b);  share = joined / (joined + split)
  fL, fR, fP = counts of the two vord types and of the pair in the box source (covariates)
Usage: python3 -I s96_join_labels.py"""
import re, json, pickle, collections
UNIT = re.compile(r'c[ktpf]h|ch|sh|[a-z]'); un = lambda w: tuple(UNIT.findall(w)); leaf = lambda f: (re.match(r'f(\d+)', f).group(1) if re.match(r'f(\d+)', f) else f)
Z = 'ext2/voynich-units/voynich_decipherment_repro_bundle/voynich_calibration_sources/ZL3b.txt'; LOC = re.compile(r'^<(f\w+?)\.(\w+),(.)(\w+)>\s*(.*)$'); HDR = re.compile(r'^<(f\w+)>\s+<!\s*(.*?)>')
inv = collections.defaultdict(collections.Counter); spl = collections.defaultdict(collections.Counter); hdr = {}; ntok = 0
for raw in open(Z, encoding='utf-8', errors='replace'):
    h = HDR.match(raw)
    if h: hdr[h.group(1)] = dict(x.split('=', 1) for x in h.group(2).split() if '=' in x); continue
    m = LOC.match(raw.rstrip('\n'))
    if not m: continue
    fol, body = m.group(1), m.group(5); body = re.sub(r'<![^>]*>', '', body).replace('<%>', '').replace('<$>', ''); body = re.sub(r'\[([^:\]]*):[^\]]*\]', r'\1', body); body = re.sub(r'\{([^}]*)\}', r'\1', body); body = re.sub(r'@\d+;', '?', body).replace('!', '').replace("'", '')
    for seg in re.split(r'<[^>]*>', body):
        parts = re.split(r'([.,]+)', seg.strip().strip('.,')); ws = parts[0::2]
        for i, w in enumerate(ws):
            if not re.fullmatch(r'[a-z]+', w): continue
            inv[un(w)][fol] += 1; ntok += 1
            if i + 1 < len(ws) and re.fullmatch(r'[a-z]+', ws[i + 1]): spl[(un(w), un(ws[i + 1]))][fol] += 1
BX = json.load(open('ext3/voynichstats_spaces/voynichese-boxes.json'))['folios']; invB = collections.defaultdict(collections.Counter); tf = collections.Counter(); pf = collections.Counter()
for f, p in BX.items():
    prev = None
    for b in p['boxes']:
        w = b[5] or ''
        if not re.fullmatch(r'[a-z]+', w): prev = None; continue
        invB[un(w)][f] += 1; tf[w] += 1
        if prev and prev[0] == b[4] and b[4] > 0: pf[(prev[1], w)] += 1
        prev = (b[4], w)
K = pickle.load(open('work/T14_key.pkl', 'rb')); LAB = {}
other = lambda C, lf, only=None: sum(c for fo, c in C.items() if leaf(fo) != lf and (only is None or hdr.get(fo, {}).get('$L') == only))
for i, k in K.items():
    A, Bq = un(k['L']), un(k['R']); lf = leaf(k['f']); j = other(inv.get(A + Bq, {}), lf); s = other(spl.get((A, Bq), {}), lf)
    LAB[i] = dict(J=int(j >= 1), Jrev=int(other(inv.get(Bq + A, {}), lf) >= 1), Jbox=int(other(invB.get(A + Bq, {}), lf) >= 1), JB=int(other(inv.get(A + Bq, {}), lf, 'B') >= 1), joined=j, split=s,
                  share=(j / (j + s) if j + s else None), same_leaf_joined=sum(c for fo, c in inv.get(A + Bq, {}).items() if leaf(fo) == lf), fL=tf[k['L']], fR=tf[k['R']], fP=pf[(k['L'], k['R'])], nL=len(A), nR=len(Bq), l2=''.join(A[-2:]), r2=''.join(Bq[:2]))
pickle.dump(LAB, open('work/T15_labels.pkl', 'wb'))
if __name__ == '__main__':
    PG = json.load(open('work/T14_pages_scale.json')); ids = [i for i, k in K.items() if PG[k['f']]['cw'] >= 13]; n = len(ids); m = lambda key: sum(LAB[i][key] for i in ids) / n
    print('ZL3b clean vord tokens', ntok, 'types', len(inv), '| box words', sum(tf.values()), 'types', len(tf)); print('breaks labelled on usable pages', n, '| pair types', len({(K[i]['L'], K[i]['R']) for i in ids}))
    print('share with a joined form on another leaf: J %.3f | reversed order %.3f | box source %.3f | language B only %.3f | J and Jbox agree %.3f' % (m('J'), m('Jrev'), m('Jbox'), m('JB'), sum(LAB[i]['J'] == LAB[i]['Jbox'] for i in ids) / n))
    cap = lambda v: min(v, 6)
    for nm, key in (('left vord glyph count', 'nL'), ('right vord glyph count', 'nR')):
        t = collections.defaultdict(list); [t[cap(LAB[i][key])].append(LAB[i]['J']) for i in ids]; print(f'J by {nm}:', {k: (len(v), round(sum(v) / len(v), 2)) for k, v in sorted(t.items())})
    b3 = [i for i in ids if LAB[i]['nL'] >= 3 and LAB[i]['nR'] >= 3]; print('both parts three glyphs or more:', len(b3), 'J share %.3f' % (sum(LAB[i]['J'] for i in b3) / len(b3)))
    cls = collections.Counter(('never joined, seen split elsewhere' if LAB[i]['split'] else 'never joined, not seen elsewhere') if not LAB[i]['joined'] else ('joined share up to 0.2' if LAB[i]['share'] <= .2 else 'joined share 0.2 to 0.6' if LAB[i]['share'] <= .6 else 'joined share over 0.6') for i in ids); print('dose classes', dict(cls))
    print('joined tokens on other leaves, classes:', dict(collections.Counter('0' if not LAB[i]['joined'] else '1' if LAB[i]['joined'] == 1 else '2-4' if LAB[i]['joined'] <= 4 else '5+' for i in ids)))
    top = collections.Counter((K[i]['L'], K[i]['R']) for i in ids).most_common(14); first = {(K[i]['L'], K[i]['R']): i for i in ids}; print('commonest pairs (breaks, J, joined, split elsewhere):', [(a + ' ' + b, c, LAB[first[(a, b)]]['J'], LAB[first[(a, b)]]['joined'], LAB[first[(a, b)]]['split']) for (a, b), c in top])
