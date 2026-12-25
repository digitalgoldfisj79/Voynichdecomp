"""T52: ZL3b (voynich.nu) loader and rerun of the frozen T51 instrument. Fresh code, 23 Dec 2026."""
import re, sys, json, pickle, numpy as np
sys.path.insert(0, '/home/claude/fresh_20261223/scripts')
from t51_data import HB, glyphs
from t51_pairing import read, caps, flat, lag1, S2
F = '/home/claude/fresh_20261223/ext_zl3b/ZL3b-n.txt'; W = '/home/claude/fresh_20261223/work/'
def parse():
    """-> {folio: dict(I, L, H, loci=[dict(type, first, final, segs=[[vord,...],...] with ',' kept inside vord strings as ',')])}"""
    pages, cur = {}, None
    for ln in open(F, encoding='latin-1').read().splitlines():
        m = re.match(r'<(f\w+)>\s+<!(.*)>', ln)
        if m:
            cur = m.group(1); h = dict(re.findall(r'\$(\w)=(\w+)', m.group(2))); pages[cur] = dict(I=h.get('I'), L=h.get('L'), H=h.get('H'), loci=[]); continue
        m = re.match(r'<(f\w+)\.[^,>]+,(.)(\w)[^>]*>\s*(.*)', ln)
        if not m or m.group(1) != cur: continue
        t = m.group(4); first, final = '<%>' in t, '<$>' in t
        t = re.sub(r'<![^>]*>', '', t); t = re.sub(r'<[%$~]>', '', t); t = re.sub(r'\[([^:\]]*)[^\]]*\]', r'\1', t)
        t = t.replace('{', '').replace('}', ''); t = re.sub(r'@\d+;', 'x', t); t = t.replace('?', 'x').replace(' ', '')
        segs = [[w for w in s.split('.') if w.strip(',')] for s in t.split('<->')]
        pages[cur]['loci'].append(dict(type=m.group(3), first=first, final=final, segs=[s for s in segs if s]))
    return pages
def build(pages, folios, ptype='P', comma='break', unit='char', gapline=False, meta=False):
    P, M = [], []
    for f in folios:
        pg = []
        for lo in pages[f]['loci']:
            if ptype and lo['type'] != ptype: continue
            S = []
            for seg in lo['segs']:
                ws = []
                for w in seg:
                    parts = [x for x in w.split(',') if x] if comma == 'break' else [w.replace(',', '')]
                    ws += [p for p in parts if p]
                if ws: S.append([len(w) if unit == 'char' else len(glyphs(w)) for w in ws])
            if not S: continue
            if gapline: pg += S; M += [(lo['first'], lo['final'], len(lo['segs']) > 1)] * len(S)
            else: pg.append([x for s in S for x in s]); M.append((lo['first'], lo['final'], len(lo['segs']) > 1))
        if pg: P.append(pg)
    return (P, M) if meta else P
def deal(P, rng):
    out = []
    for pg in P:
        v = rng.permutation([x for l in pg for x in l]); i = 0; q = []
        for l in pg: q.append([int(x) for x in v[i:i + len(l)]]); i += len(l)
        out.append(q)
    return out
if __name__ == '__main__':
    pages = parse(); rng = np.random.default_rng(5707); R = {}
    HDR = [f for f, p in pages.items() if p['I'] == 'H' and p['L'] == 'B']
    print('header herbal B pages', len(HDR), 'hands', sorted({pages[f]['H'] for f in HDR}), '| of the 27:', sum(f in HDR for f in HB), 'in header set; extra:', [f for f in HDR if f not in HB][:8], '; 27 not in header set:', [f for f in HB if f not in HDR])
    cfg = [('PRIMARY 27 pages, paragraph loci, characters', HB, {}), ('27 pages, all loci', HB, dict(ptype=None)), ('27 pages, doubtful spaces joined', HB, dict(comma='join')),
           ('27 pages, glyph units', HB, dict(unit='glyph')), ('27 pages, drawing-gap segments as lines', HB, dict(gapline=True)), ('header set $I=H $L=B, paragraph loci', HDR, {})]
    for tag, fol, kw in cfg:
        P = build(pages, fol, **kw); r = read(P, caps(P), rng, 300, 200); r.update(n=int(len(flat(P))), lines=sum(len(p) for p in P), pages=len(P)); R[tag] = r
        print(f"{tag}: pages {r['pages']} lines {r['lines']} vords {r['n']} | S1 {r['S1']:+.4f} S2 {r['S2']:+.4f} | null {r['null_S1']:+.3f} ({r['sd_S1']:.3f}) {r['null_S2']:+.3f} ({r['sd_S2']:.3f}) | ex {r['ex_S1']:+.3f} r {r['r_S1']:.1f}; {r['ex_S2']:+.3f} r {r['r_S2']:.1f} | {r['verdict']}", flush=True)
    P0, M = build(pages, HB, meta=True); B = {}
    for tag, P in (('b1 interior vords, lines of 4+', [[l[1:-1] for l in pg if len(l) >= 4] for pg in P0]), ('b2 lines of 7+ vords', [[l for l in pg if len(l) >= 7] for pg in P0]), ('b3 lines of 6 or fewer', [[l for l in pg if len(l) <= 6] for pg in P0])):
        P = [pg for pg in P if pg]; s2 = S2(P, rng, 200); D = np.array([S2(deal(P, rng), rng, 10) for _ in range(300)])
        B[tag] = dict(n=int(len(flat(P))), S2=s2, null=float(D.mean()), sd=float(D.std(ddof=1)), excess=float(s2 - D.mean()), ratio=float((s2 - D.mean()) / D.std(ddof=1)))
        print(tag, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in B[tag].items()})
    L = [l for pg in P0 for l in pg]; sh = [m for l, m in zip(L, M) if len(l) <= 6]; lg = [m for l, m in zip(L, M) if len(l) > 6]
    D = dict(short_lines=len(sh), long_lines=len(lg), short_final=sum(m[1] for m in sh), long_final=sum(m[1] for m in lg), short_first=sum(m[0] for m in sh), long_first=sum(m[0] for m in lg), short_gap=sum(m[2] for m in sh), long_gap=sum(m[2] for m in lg),
             mean_len_short=float(np.mean([x for l in L if len(l) <= 6 for x in l])), mean_len_long=float(np.mean([x for l in L if len(l) > 6 for x in l])))
    print('short lines:', D); pickle.dump(dict(R=R, B=B, D=D), open(W + 't52_zl3b.pkl', 'wb'))
