import re, sys, collections, random, numpy as np
sys.path.insert(0, '/home/claude/fresh_20261223/scripts')
from t52_zl3b import F, parse
from t57_two_leaves import split, row_of
from t51_data import glyphs
def labels(join=False):
    """[(folio, I, L, subtype, [vords])] every label locus; doubtful spaces break unless join"""
    P = parse(); out, cur = [], None
    for ln in open(F, encoding='latin-1').read().splitlines():
        m = re.match(r'<(f\w+)>\s+<!(.*)>', ln)
        if m: cur = m.group(1); continue
        m = re.match(r'<(f\w+)\.[^,>]+,(.)(L\w)[^>]*>\s*(.*)', ln)
        if not m or m.group(1) != cur: continue
        t = re.sub(r'<![^>]*>', '', m.group(4)); t = re.sub(r'<[%$~]>', '', t).replace('<->', '.'); t = re.sub(r'\[([^:\]]*)[^\]]*\]', r'\1', t); t = re.sub(r'@\d+;', 'x', t).replace('{', '').replace('}', '').replace('?', 'x').replace(' ', '')
        ws = [w for w in re.split(r'[.]' if join else r'[.,]', t.replace(',', '') if join else t) if w]
        if ws: out.append((cur, P[cur]['I'], P[cur]['L'], m.group(3), ws))
    return out, P
def text_lines(P, sel, types='P'):
    return [[p for s in lo['segs'] for w in s for p in w.split(',') if p] for f, p_ in P.items() if sel(p_) for lo in p_['loci'] if lo['type'] in types]
clean = lambda w: re.fullmatch(r'[a-wyz]+', w) is not None
