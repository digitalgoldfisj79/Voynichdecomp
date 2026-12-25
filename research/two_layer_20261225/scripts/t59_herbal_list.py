"""T59 step 0: structural words in the five period herbals. Herbals only; no Voynich text is opened here."""
import json, collections, sys
HJ = '/home/claude/fresh_20261223/ext_slots/input/historical.json'
# spellings merged by meaning; diplomatic forms as they stand in the transcriptions
STRUCT = {
 'and': 'et atque atqꝫ ac qꝫ necnon'.split(),
 'is': "est e sunt sut sit esse ee fit fiut fiunt sint erit".split(),
 'its': "eius eiꝰ illius illiꝰ ipsius ipsiꝰ".split(),
 'it/this': "hoc hec hꝫ hac hanc hic id illa illud ea eo ipsa ipsum ipm eis eam eum illi illis hiis his ei".split(),
 'which': "q que quod qd quo qua quam qui quibus cui cuius cuiꝰ".split(),
 'in': 'in i'.split(), 'with': 'cum cu'.split(), 'or': "uel ul' aut seu siue".split(),
 'if': 'si'.split(), 'when': 'quando qn'.split(), 'to': 'ad'.split(), 'from': 'ex de a ab'.split(),
 'on': 'super sup'.split(), 'against': "contra ꝯtra ꝯt' cont'".split(), 'thus': 'sic sicut ita'.split(),
 'so that': 'ut'.split(), 'but': "sed sꝫ autem aut' uero u'o".split(), 'because': 'quia quoniam propter enim nam'.split(),
 'item': "item it' idem similiter s' silr".split(), 'take': 'recipe rꝫ ℞ accipe'.split(), 'etc': "ꝛc etc cetera".split(),
 'by/for': "p per pro ꝓ".split(), 'has': "habet habens hꝫt".split(), 'helps': "confert ꝯfert ualet ualꝫ iuuat ꝓdest prodest".split(), 'cures': 'curat sanat'.split(), 'provokes': "prouocat ꝓuocat pgat purgat facit".split(), 'removes': "tollit auffert aufert fugat expellit resoluit".split(), 'virtue': "uirtus u'tꝰ uim uires".split(), 'said': "dicitur dr dicit dicut dicunt".split()}
W2S = {}
for k, v in STRUCT.items():
    for w in v: W2S.setdefault(w, k)
def load():
    H = json.load(open(HJ)); return H['texts'], H['p104']
def stream(entry, props, struct):
    """one herbal entry in its own order: tagged words on the list, structural words on the list, everything else left out"""
    out = []
    for w, t in entry:
        if t in props: out.append(t)
        elif t is None and W2S.get(w) in struct: out.append('+' + W2S[w])
    return out
if __name__ == '__main__':
    T, p104 = load(); ent = [(s, k, e) for s, E in T.items() for k, e in E.items()]; print('entries', len(ent), 'words', sum(len(e) for *_, e in ent))
    rows = []
    for k in STRUCT:
        per = {s: sum(W2S.get(w) == k and t is None for e in E.values() for w, t in e) / sum(map(len, E.values())) for s, E in T.items()}
        rows.append((k, sum(any(W2S.get(w) == k and t is None for w, t in e) for *_, e in ent) / len(ent), sum(v > 0 for v in per.values()), per))
    print(f"{'word':10s} in entries  sources  share of all words in " + ' '.join(T))
    for k, a, b, per in sorted(rows, key=lambda x: -x[1]): print(f"{k:10s} {a:6.0%} {b:6d}    " + ' '.join(f'{v:6.2%}' for v in per.values()))
