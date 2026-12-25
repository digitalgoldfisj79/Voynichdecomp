"""T79 step 1: a wider pool of concepts in both languages, and each book's own 104. No Voynich text opened, no score seen."""
import importlib.util, collections, re, numpy as np
B = '/home/claude/fresh_20261223/'; sp = importlib.util.spec_from_file_location('t78', B + 'scripts/t78_tags.py'); T = importlib.util.module_from_spec(sp); sp.loader.exec_module(T); H = T.G.H; P104 = T.G.P104
NEW = 'med/body med/limb med/loins med/flux med/stool med/plague'.split()          # in neither list so far; both languages below
POOL = sorted({g for b in H['texts'].values() for e in b.values() for _, g in e if g and not g.startswith('mod/')} | set(NEW))
def add(t, ws):
    for w in ws.split(): T.M[w] = [t]
for t, ws in {'medium/wine': 'wein', 'medium/honey': 'honig', 'medium/oil': 'öl ol baumöl boemoley rosenöl dillöl leinöl kamillenöl bittermandelöl', 'medium/water': 'wasser rosenwasser regenwasser gerstenwasser fenchelwasser endivienwasser eppichwasser kürbiswasser rettichwasser', 'medium/vinegar': 'essich', 'medium/milk': 'milch frauwenmilch', 'medium/mead': 'honigwasser hoynichwasser',
 'medium/salt': 'salz', 'medium/fat': 'schmalz speck fett', 'medium/egg': 'ei eiweisz eidotter', 'medium/flour': 'mehl', 'medium/bread': 'brot', 'medium/syrup': 'syropel sirup syrop', 'medium/wax': 'wachs', 'medium/almond': 'mandel', 'medium/butter': 'butter', 'medium/sugar': 'zucker tzucker zuckerkand rosenzucker',
 'med/inflammation': 'entzünden', 'med/haemorrhoids': 'fyckalater fygblatter feigblatter', 'med/vein': 'ader', 'med/gum': 'zanfleisch zahnfleisch', 'med/hip': 'hüfte', 'med/brain': 'hirn gebregen bregen', 'med/thirst': 'durst', 'med/consumption': 'schwindsucht schwyntsucht', 'med/birth': 'geburt gebären', 'med/ribs': 'rippe', 'med/genitals': 'gemächt scham mannesding',
 'med/catarrh': 'schnupfen', 'med/paralysis': 'lähme leme lahm lähmung', 'med/dimness': 'dunkel dunkelheit', 'med/melancholy': 'melancholie', 'med/throat': 'kehle hals', 'med/sweat': 'schweisz schwitzen', 'med/fracture': 'bruch', 'med/bone': 'bein', 'med/breathlessness': 'athem', 'med/nail': 'nagel', 'med/boil': 'beule', 'med/conception': 'empfangen', 'med/testicle': 'hoden', 'med/lip': 'lefze',
 'admin/bind': 'binden hängen aufhängen', 'admin/rinse': 'gurgeln', 'admin/wash': 'waschen abwaschen zwagen', 'prep/gather': 'sammeln', 'prep/heat': 'wärmen erwärmen warmen', 'prep/roast': 'braten', 'prep/burn': 'brennen asche', 'part/bark': 'rinde', 'part/resin': 'gummi harz', 'part/nut': 'nusz haselnusz hasellnusz welschnusz', 'part/thorn': 'dorn', 'part/wood': 'holz',
 'med/body': 'leib', 'med/limb': 'glied gliegen', 'med/loins': 'lende', 'med/flux': 'flusz', 'med/stool': 'stuhlgang stoelgang', 'med/plague': 'pestilenz'}.items(): add(t, ws)
T.SPELL[1:1] = [(re.compile(a), [b]) for a, b in [(r'^ei[s]*ich$', 'medium/vinegar'), (r'^hoinich$', 'medium/honey'), (r'^uass?zs?(eren)?$|^uasseren$', 'medium/water'), (r'^oli$|^boemoli$|^oeli$', 'medium/oil'), (r'^gu?m+i$', 'part/resin'), (r'^ei$', 'medium/egg'), (r'mell?$|^me[il]+e$|^maell$|^m[ae][ei]ll?$|mele$', 'medium/flour'), (r'^liu?e?s?$|^liu?e$|^liue[sn]?$|^lief$', 'med/body'), (r'^glige[rt]*$|^glieder$', 'med/limb'), (r'^flu[io]+s+z*$|^fluisz$|^flussen$', 'med/flux'),
 (r'^stoi?e?lgen', 'med/stool'), (r'^keele?n$|^keele$', 'med/throat'), (r'^hirnen$|^hiern$', 'med/brain'), (r'^sueis$', 'med/sweat'), (r'^lentden$|^lenden$', 'med/loins'), (r'^pestelen', 'med/plague'), (r'^nüssen$|nüsz?$', 'part/nut'), (r'^hoiltz$', 'part/wood'), (r'^squinanc', 'med/throat'), (r'^melancolei$', 'med/melancholy')]]
LNEW = [(re.compile(a), b) for a, b in [(r'^corp(us|ꝰ|or|ore|oris|ori)', 'med/body'), (r'^m[e]?m?br(a|is|o|u|ꝯ)|^mebr', 'med/limb'), (r'^lu(m)?b(is|os|oꝝ|orum|i)?$', 'med/loins'), (r'^flux', 'med/flux'), (r'^egest|^secess', 'med/stool'), (r'^pest(if|il|is|em|e$)', 'med/plague')]]
def latin():
    """every pool concept, chapter/making slips out"""
    out = []
    for s, E in H['texts'].items():
        for k, e in E.items():
            l = []
            for w, g in e:
                if g and w not in T.G.BADLAT and g in POOL: l.append(g)
                elif not g:
                    for a, b in LNEW:
                        if a.search(w): l.append(b); break
            out.append((s, k, l))
    return out
LAT = latin(); FULL = {'silvatico': [x for x in LAT if x[0] == 'silvatico'], 'verse': [x for x in LAT if x[0] == 'verse'], 'latin': LAT, 'gart': T.entries('F205'), 'herbal1511': T.entries('F167', 45)}
def own(E):
    c = collections.Counter(x for *_, e in E for x in e); return sorted(c, key=lambda k: (-c[k], k))[:104]
def cut(E, L): L = set(L); return [(a, b, [x for x in e if x in L]) for a, b, e in E]
def spread(E): c = collections.Counter(x for *_, e in E for x in e); N = sum(c.values()); return float(np.exp(-sum(v / N * np.log(v / N) for v in c.values())))
if __name__ == '__main__':
    print('pool', len(POOL)); OLD = {k: cut(E, P104) for k, E in FULL.items()}
    for k, E in FULL.items():
        O = own(E); C = cut(E, O); n = sum(len(e) for *_, e in E); rep = lambda E: sum(a == b for *_, e in E for a, b in zip(e, e[1:])) / sum(len(e) for *_, e in E); cc = collections.Counter(x for *_, e in E for x in e)
        print(f"\n{k}: pool tags {n}, concepts used {len(cc)} | old list: tags {sum(len(e) for *_,e in OLD[k])} concepts {len({x for *_,e in OLD[k] for x in e})} spread {spread(OLD[k]):.1f} repeats {rep(OLD[k]):.1%} | own list: tags {sum(len(e) for *_,e in C)} lines used {len(O)} spread {spread(C):.1f} repeats {rep(C):.1%} rarest {cc[O[-1]]}x\n  top {[(x.split('/')[1], cc[x]) for x in O[:12]]}\n  on own list, not on the 104: {[x.split('/')[1] for x in O if x not in P104]}")
    import random; random.seed(79)
    for k in ('F205', 'F167'):
        o, R, TT, L = T.tag(k); o = [x for x in o if x[1][0] not in P104]; print('\n', k, len(o)); [print('  ', x[1][0].split('/')[1], '|', ' '.join(r[1] for r in R[max(0, x[2] - 3):x[2]]), '[' + R[x[2]][1] + ']', ' '.join(r[1] for r in R[x[2] + 1:x[2] + 3])) for x in random.sample(o, 40)]
