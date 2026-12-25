"""T16 step 1: a role score for every vord type, from the ZL3b lexicon alone.  NO WIDTH IS READ HERE.
For a vord w (glyph units), over all whole-vord tokens of ZL3b:
  H = tokens of longer vords that BEGIN with w;  T = tokens of longer vords that END with w;  role = log2((1 + H) / (1 + T))   (primary, as announced)
  variant 1: the remainder must be two glyphs or more;  variant 2: the remainder must itself be a vord seen five times or more
Positive role = mostly the start of longer vords (head-like); negative = mostly the end (tail-like).
Also the plain glyph partitions of each vord (first 1, first 2, last 1, last 2, last 3 glyphs).
Usage: python3 -I s101_roles.py"""
import re, json, pickle, math, collections
UNIT = re.compile(r'c[ktpf]h|ch|sh|[a-z]'); un = lambda w: tuple(UNIT.findall(w))
Z = 'ext2/voynich-units/voynich_decipherment_repro_bundle/voynich_calibration_sources/ZL3b.txt'; LOC = re.compile(r'^<(f\w+?)\.(\w+),(.)(\w+)>\s*(.*)$'); cnt = collections.Counter()
for raw in open(Z, encoding='utf-8', errors='replace'):
    m = LOC.match(raw.rstrip('\n'))
    if not m: continue
    body = m.group(5); body = re.sub(r'<![^>]*>', '', body).replace('<%>', '').replace('<$>', ''); body = re.sub(r'\[([^:\]]*):[^\]]*\]', r'\1', body); body = re.sub(r'\{([^}]*)\}', r'\1', body); body = re.sub(r'@\d+;', '?', body).replace('!', '').replace("'", '')
    for seg in re.split(r'<[^>]*>', body):
        for w in re.split(r'[.,]+', seg):
            if re.fullmatch(r'[a-z]+', w): cnt[un(w)] += 1
H = [collections.Counter() for _ in range(3)]; T = [collections.Counter() for _ in range(3)]
for v, c in cnt.items():
    for k in range(1, len(v)):
        p, s = v[:k], v[k:]; H[0][p] += c; T[0][s] += c
        if len(s) >= 2: H[1][p] += c
        if len(p) >= 2: T[1][s] += c
        if cnt.get(s, 0) >= 5: H[2][p] += c
        if cnt.get(p, 0) >= 5: T[2][s] += c
def role(w):
    u = un(w); o = dict(n=len(u), free=cnt.get(u, 0), first_1=u[0], first_2=''.join(u[:2]), last_1=u[-1], last_2=''.join(u[-2:]), last_3=''.join(u[-3:]))
    for j, nm in enumerate(('role', 'role_v1', 'role_v2')): o[nm] = math.log2((1 + H[j][u]) / (1 + T[j][u])); o[nm + '_H'] = H[j][u]; o[nm + '_T'] = T[j][u]
    return o
K = pickle.load(open('work/T14_key.pkl', 'rb')); types = {k['L'] for k in K.values()} | {k['R'] for k in K.values()}; ROLE = {w: role(w) for w in types}
# the same for box-source words of every page, so that language A pages can be scored later
BX = json.load(open('ext3/voynichstats_spaces/voynichese-boxes.json'))['folios']
for p in BX.values():
    for b in p['boxes']:
        w = b[5] or ''
        if re.fullmatch(r'[a-z]+', w) and w not in ROLE: ROLE[w] = role(w)
pickle.dump(ROLE, open('work/T16_roles.pkl', 'wb'))
if __name__ == '__main__':
    import numpy as np
    fr = collections.Counter(); [fr.update([k['L'], k['R']]) for k in K.values()]; top = [w for w, _ in fr.most_common(400) if ROLE[w]['n'] >= 2]
    a = np.array([[ROLE[w]['role'], ROLE[w]['role_v1'], ROLE[w]['role_v2']] for w in top]); print('vord types scored', len(ROLE), '| among the 400 commonest in the measured breaks with two glyphs or more:', len(top))
    print('role quantiles 10/50/90:', [round(float(q), 2) for q in np.quantile(a[:, 0], [.1, .5, .9])], '| correlation primary with variant 1: %.2f, with variant 2: %.2f' % (np.corrcoef(a[:, 0], a[:, 1])[0, 1], np.corrcoef(a[:, 0], a[:, 2])[0, 1]))
    c40 = [w for w, _ in fr.most_common(60) if ROLE[w]['n'] >= 2][:40]; print('commonest vords, role (H, T):', '  '.join(f"{w} {ROLE[w]['role']:+.1f} ({ROLE[w]['role_H']},{ROLE[w]['role_T']})" for w in c40))
