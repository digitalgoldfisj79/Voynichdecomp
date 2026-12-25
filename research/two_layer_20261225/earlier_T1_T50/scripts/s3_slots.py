"""s3: vowel-before-final structure on both sides.
Voynich: split word as STEM + V + C where C in {iin-group->n, l, r, y, s, m, d}; V in {a, o, e, ee, eee, ''}.
Latin: last vowel + trailing consonant cluster (abbreviation signs expanded to their consonant class).
Usage: python3 -I s3_slots.py <slim.json> <s2_latin.pkl> <outdir>"""
import json, re, sys, collections, pickle
slim, lpk, out = sys.argv[1:4]
d = json.load(open(slim))
fnum = lambda f: int(re.match(r'f(\d+)', f).group(1))
herb = lambda f: (1 <= fnum(f) <= 57 and f != 'f57v') or fnum(f) in (65, 66)
VW = []
for fol, lines in d['pages'].items():
    if not herb(fol): continue
    for ln, rec in lines.items():
        t = rec.get('t', {}).get('ZLZB')
        if t: VW += [w for w in re.split(r'[ .]+', t) if w and re.fullmatch(r'[a-z]+', w)]
def vsplit(w):
    m = re.match(r'^(.*?)(a|o|eee|ee|e|)(i{1,3}n|i{1,3}r|i{1,3}l|i{1,3}m|dy|l|r|y|s|m|n|d|)$', w)
    stem, V, C = m.groups()
    Cc = 'n' if re.fullmatch(r'i+n|n', C) else ('r' if re.fullmatch(r'i+r', C) else C)
    return stem, V, Cc
tab = collections.Counter(); 
for w in VW:
    s, V, C = vsplit(w); tab[(V, C)] += 1
Cs = ['n','l','r','y','dy','s','m','d','']; Vs = ['a','o','e','ee','eee','']
print(f'VOYNICH herbal  N={len(VW)}   rows = vowel glyph before final, cols = final consonant class')
print('      ' + ''.join(f'{c or "∅":>7s}' for c in Cs) + '   row%')
for V in Vs:
    tot = sum(tab[(V, c)] for c in Cs)
    print(f'{V or "∅":>5s} ' + ''.join(f'{tab[(V,c)]/len(VW)*100:7.1f}' for c in Cs) + f'  {tot/len(VW)*100:5.1f}')
print('col% ' + ''.join(f'{sum(tab[(v,c)] for v in Vs)/len(VW)*100:7.1f}' for c in Cs))

L = pickle.load(open(lpk, 'rb')); ws = L['ws']
EXP = {'ꝰ':'us','ꝫ':'bus','ꝝ':'rum','ꝯ':'os','t̃':'tur','u̅':'um','ū':'um','ē':'em','ā':'am','ō':'om','ī':'im','\u0305':'m','\u0304':'m','\u0303':'r'}
def expand_end(w):
    for k in sorted(EXP, key=len, reverse=True):
        if w.endswith(k): return w[:-len(k)] + EXP[k]
    return w
lt = collections.Counter()
for w in ws:
    e = expand_end(re.sub("['’]", '', w))
    m = re.search(r'([aeiouy]?)([^aeiouy]*)$', e)
    V, C = m.groups(); C = C[-1:] if C else ''
    lt[(V, C)] += 1
LC = ['m','s','t','r','n','l','d','c','x','']; LV = ['a','e','i','o','u','']
print(f'\nLATIN Georgenberg herbal N={len(ws)}   rows = last vowel, cols = final consonant (abbreviations expanded)')
print('      ' + ''.join(f'{c or "∅":>7s}' for c in LC) + '   row%')
for V in LV:
    tot = sum(lt[(V, c)] for c in LC)
    print(f'{V or "∅":>5s} ' + ''.join(f'{lt[(V,c)]/len(ws)*100:7.1f}' for c in LC) + f'  {tot/len(ws)*100:5.1f}')
print('col% ' + ''.join(f'{sum(lt[(v,c)] for v in LV)/len(ws)*100:7.1f}' for c in LC))
pickle.dump(dict(vtab=tab, ltab=lt, VW=VW), open(f'{out}/s3_slots.pkl', 'wb'))
