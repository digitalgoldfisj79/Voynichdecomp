"""T29b: is the ROOM effect geometry?  B1 length held, B2 real width from the word boxes, B3 period texts.  Usage: python3 s173_room_bounds.py"""
import sys; sys.argv = ['x', 'none']; exec(compile(open('/home/claude/scripts/s171_entry_fill_real.py').read().rsplit("if __name__ ==", 1)[0], "s171", "exec"), globals())
import difflib, statistics as st
_perm = perm
def perm(w, s, g): o, m, v = _perm(w, s, g); return o, m, max(v, 0.0)                    # rounding can leave a variance of -1e-20 where a score never varies
from concurrent.futures import ProcessPoolExecutor
def room(line_score, x, page):
    _, pg = np.unique(page, return_inverse=True); c = np.bincount(pg); w = x - (np.bincount(pg, x) / c)[pg]; o, e, v = perm(w / (w * w).sum(), line_score, pg); return o - e, v ** .5, (o - e) / v ** .5
def lines_of(A, last, units, held):
    """per line: number, page, words, mean scores of the interior (length held or not)"""
    inn = (A['idx'] > 0) & (A['idx'] < A['n'] - 1) & (A['n'] >= 5); S = A['S'][:, inn].copy(); ln = np.array([min(len(units(w)), 8) for w in A['toks']])[inn]
    if held:
        m = np.bincount(ln)
        for k in range(4): S[k] -= (np.bincount(ln, S[k]) / np.maximum(m, 1))[ln]
    lid = A['lid'][inn]; u, g = np.unique(lid, return_inverse=True); c = np.bincount(g); M = np.stack([np.bincount(g, S[k]) / c for k in range(4)]); keep = np.array([i not in last for i in u]); return u[keep], np.array([A['lines'][i][0] for i in u])[keep], np.array([A['lines'][i][1] for i in u], float)[keep], M[:, keep], np.bincount(g, ln)[keep] / c[keep]
def widths(names, pages, units):
    """written width of each line from the word boxes (Takahashi word boxes lined up with the lines by text), as a share of the page width, interruptions over 4% of the page taken out"""
    B = json.load(open('ext3/voynichstats_spaces/voynichese-boxes.json'))['folios']; W = {}; k0 = 0
    for nm, pg in zip(names, pages):
        bl = collections.OrderedDict()
        for x, y, w, h, l, t in (B[nm]['boxes'] if nm in B else []): bl.setdefault(l, []).append((x, w, t))
        ref = [''.join(l) for l in pg]; j0 = 0
        for l, b in bl.items():
            t = ''.join(q[2] for q in sorted(b)); r = [(difflib.SequenceMatcher(None, t, ref[j], autojunk=False).ratio(), j) for j in range(j0, min(len(ref), j0 + 4))]
            if not r or max(r)[0] < .5: continue
            j = max(r)[1]; j0 = j + 1; b = sorted(b); gaps = [b[i + 1][0] - b[i][0] - b[i][1] for i in range(len(b) - 1)]; W[k0 + j] = (b[-1][0] + b[-1][1] - b[0][0] - sum(g - 102 for g in gaps if g > 400)) / 10000
        k0 += len(pg)
    return W
def real(layer):
    P, last, U, names = herbalA(layer); A = scores(P, U); O = {}; print('\n' + layer)
    for held in (False, True):
        u, pg, n, M, ml = lines_of(A, last, U, held)
        for k, nm in enumerate(NAMES): r = room(M[k], n, pg); O[f'per vord, {nm}, ' + ('length held' if held else 'plain')] = r; print(f'  {"B1 length held" if held else "plain":15s} per extra vord: {nm:7s} {r[0]:+.4f} (SD {r[1]:.4f}; {r[2]:+.1f} SD)')
    r = room(ml, n, pg); O['mean vord length per vord'] = r; print(f'  mean vord length per extra vord {r[0]:+.4f} ({r[2]:+.1f} SD)'); W = widths(names, P, U); ok = np.array([i in W for i in u]); x = np.array([W.get(i, 0) for i in u]) * 10; print(f'  lines with a measured width {ok.sum()} of {len(u)}; width {np.mean(x[ok]) / 10:.0%} of the page on average, SD inside a page {np.std(np.concatenate([x[ok & (pg == p)] - x[ok & (pg == p)].mean() for p in np.unique(pg[ok])])) / 10:.1%}')
    for held in (False, True):
        u, pg, n, M, ml = lines_of(A, last, U, held)
        for k, nm in enumerate(NAMES): r = room(M[k][ok], x[ok], pg[ok]); O[f'per tenth of page width, {nm}, ' + ('length held' if held else 'plain')] = r; print(f'  {"B2 length held" if held else "B2 plain":15s} per tenth of page width: {nm:7s} {r[0]:+.4f} (SD {r[1]:.4f}; {r[2]:+.1f} SD)')
    r = room(n[ok], x[ok], pg[ok]); O['vords per tenth of page width'] = r; print(f'  vords per tenth of page width {r[0]:+.2f} ({r[2]:+.1f} SD)'); return O
def yard(job):
    k, g, bl = job; r = measure(bl, list); A = scores(bl, list); u, pg, n, M, ml = lines_of(A, set(), list, True); h = room(M[1], n, pg) if len(u) > 60 else (0, 1, 0); return dict(text=k, group=g, held_room_stock=h, **{q: r[q] for q in KEYS}, words=r['interior words'])
if __name__ == '__main__':
    OUT = {l: real(l) for l in ('ZLZB', 'TTLI')}
    T = pickle.load(open('work/T28_texts.pkl', 'rb'))['T']; BR = pickle.load(open('work/T28_broken.pkl', 'rb')); CL = pickle.load(open('work/T28_clauses.pkl', 'rb')); jobs = []
    for o in json.load(open('work/T28_bounds.json')):
        k = o['text']
        if '| clauses' in k: L = [l for l in CL[k.split(' | ')[0]]['lines'] if len(l) <= 16]; bl = [L[i:i + 30] for i in range(0, len(L), 30)]
        elif k in BR: bl = BR[k]
        elif k in T: bl = T[k]['blocks'] if len(T[k]['blocks']) > 1 else [T[k]['blocks'][0][i:i + 36] for i in range(0, len(T[k]['blocks'][0]), 36)]
        else: continue
        if sum(map(len, bl)) > 6000: bl = bl[:max(1, int(len(bl) * 6000 / sum(map(len, bl))))]
        jobs.append((k, o['group'], bl))
    with ProcessPoolExecutor(2) as ex: Y = list(ex.map(yard, jobs, chunksize=4))
    OUT['yardsticks'] = Y; json.dump(OUT, open('work/T29_bounds.json', 'w'), indent=1); print('\nB3 period texts (z; median [lowest, highest], share at +3 SD, share at -3 SD)')
    for g in ('prose', 'charters', 'verse written on', 'verse by the line', "verse by an edition's lines", 'records', 'recipes cut one clause per line', 'recipes cut one clause per line (small or 13th c.)'):
        R = [y for y in Y if y['group'] == g]; print(f' {g} ({len(R)})')
        for q in ('PLACE OWN', 'PLACE STOCK', 'PLACE ONEOFF', 'PLACE COPY', 'ROOM STOCK', 'ROOM ONEOFF'): z = [y[q][2] for y in R]; e = [y[q][0] for y in R]; print(f'    {q:13s} z {st.median(z):+5.1f} [{min(z):+.1f}, {max(z):+.1f}]  +3: {sum(v >= 3 for v in z)}/{len(z)}  -3: {sum(v <= -3 for v in z)}/{len(z)}  effect {st.median(e):+.4f} [{min(e):+.4f}, {max(e):+.4f}]')
        z = [y['held_room_stock'][2] for y in R]; print(f'    ROOM STOCK, length held: z {st.median(z):+5.1f} [{min(z):+.1f}, {max(z):+.1f}]  +3: {sum(v >= 3 for v in z)}/{len(z)}')
