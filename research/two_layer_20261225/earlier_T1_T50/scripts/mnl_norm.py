"""Middle Dutch diplomatic plain_txt (SofieMoors controlcorpus) -> normalised word lines."""
import re, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from german_norm import norm_de
def mnl_lines(path):
    out = []
    for line in open(path, encoding='utf-8').read().split('\n'):
        if 'missing' in line.lower(): continue
        toks = line.split()
        if toks and ('_' in toks[0] or re.search(r'\d', toks[0])): toks = toks[1:]
        ws = []
        for t in toks:
            t = t.replace('ʼ', 'er').replace('ꝫ', 'et')
            w = norm_de(t)
            if w and re.search(r'[aeiouy]', w): ws.append(w)
        if ws: out.append(ws)
    return out
