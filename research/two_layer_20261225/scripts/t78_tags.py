"""T78 step 2: one tagger for every German book (ReF), same 104 concepts, by dictionary form. No Voynich text opened, no score seen."""
import pickle, collections, re, importlib.util
B = '/home/claude/fresh_20261223/'; s_ = importlib.util.spec_from_file_location('gtags', B + 'scripts/t76_german_tags.py'); G = importlib.util.module_from_spec(s_); s_.loader.exec_module(G)
M = dict(G.M)
def add(t, ws):
    for w in ws.split(): M[w] = t.split('+')
add('part/leaf', 'blayder bleider bleyder'); add('part/root', 'ibyschwurzel ybischwurzel ybyschwurzel alantwurzel'); add('part/juice', 'wegerichsaft'); add('med/swelling', 'schwellen erswollen geschwellen'); add('med/wound', 'wund wunden verwundung hauptwunde'); add('med/poison', 'vergift gift')
add('admin/eat', 'speise'); add('admin/drink', 'austrinken trunk drunk getränk'); add('admin/smear', 'aufstreichen anstreichen'); add('admin/poultice', 'wuntpflaster pflastern'); add('admin/apply', 'auflegen überlegen'); add('med/cold', 'kältin'); add('med/ulcer', 'geschwur'); add('med/hair', 'har')
add('med/child', 'kindel kindlein'); add('med/female', 'weib'); add('med/sleep', 'schlaf'); add('med/gout', 'gicht gihte'); add('med/scabies', 'raude grind'); add('med/anus', 'arsch'); add('med/breast', 'brüstlein'); add('prep/Divide solids', 'zerstoszen'); add('prep/Cook or decoct', 'insieden einseiden'); add('part/branch', 'zweig'); add('med/skin', 'häutlein'); add('med/tooth', 'zantsiechtum')
BOOKS = dict(F205='Gart 1485', F167='herbal 1511', F120='Ulm wounds', F292='Pfalzpaint wounds', F073='surgery 1497', F116='health and stars 1443', F001='Book of Nature c.1350-75')
D = {k: pickle.load(open(B + f'work/t78/{k}.pkl', 'rb')) for k in BOOKS}
def norm(w):
    w = w.lower().replace('\u200d', '').replace('=', '').replace('ſ', 's').replace('ß', 'sz').replace('í', 'i').replace('ẏ', 'y'); return re.sub(r'[^\w]', '', w).replace('y', 'i').replace('v', 'u').replace('w', 'u').replace('j', 'i')
def rows(k): return [(i, d, a, l.strip(), p) for i, d, a, l, p in D[k]['tokens'] if re.search(r'\w', a or d) and not p.startswith('$')]
SP = collections.defaultdict(collections.Counter)
for k in BOOKS:
    for _, d, a, l, p in rows(k):
        if l and not p.startswith('FM'): SP[norm(a or d)][l] += 1
FILL = {w: c.most_common(1)[0][0] for w, c in SP.items() if len(w) > 2 and c.most_common(1)[0][1] >= .8 * sum(c.values())}
SPELL = [(re.compile(a), b.split('+')) for a, b in [   # only for words the corpus leaves without a dictionary form; spellings as norm() gives them
 (r'^(tzo|zu)sam', ''), (r'^harnstain$', 'med/urine+med/stone'), (r'^houffte?ue$|^houfftue$', 'med/head+med/pain'), (r'(^|holder)bl(a|e|ae|ai)(d|dt|tt)er', 'part/leaf'), (r'saff(tz?)?$', 'part/juice'), (r'saem(s|en)?$', 'part/seed'), (r'^(ge|etz|buchszen)?(b|p)ulu?e?r', 'prep/Divide solids'), (r'(pla|pfla|perfla)e?st', 'admin/poultice'),
 (r'^(ge)?sott|^s(ü|eu)dt?(e|et)?$', 'prep/Cook or decoct'), (r'^gelagt$', 'admin/apply'), (r'^genoemen$|^nützen$|^nutzse', 'admin/take'), (r'^dr[io]nck|^trangk|^uundt?tranck$', 'admin/drink'), (r'^ei?sse(n)?$|^isse$', 'admin/eat'), (r'^gestri[gc]h?en$|^(ge)?smir(e|en|et)?$', 'admin/smear'), (r'^bu(oi|i)ch$', 'med/abdomen'),
 (r'^o(e)?u(i)?gh?en$', 'med/eye'), (r'^hu(o)?it$', 'med/skin'), (r'^(spil)?u(u|ü)rm(e|elin)?$', 'med/worms'), (r'^uethun$|^uetage$|^s(ch)?m[ei]rtzen$', 'med/pain'), (r'^oiren$', 'med/ear'), (r'^[fu]e?[uü]cht(ung|ig?ch?t?i?ch?[ck]h?[ae]it|ikeit|enisse|in$)|^feuchticheit$|^fuchticheit$', 'med/humour'), (r'^gesueir', 'med/ulcer'), (r'^uissetz', 'med/leprosy'), (r'^grint$|^ruidich', 'med/scabies'),
 (r'^uun(t)?de(n|nn)?$', 'med/wound'), (r'^biss?z+$|^tierbisz$', 'med/bite'), (r'^hiitz|^hitzden|^hitzich|^heitzde', 'med/heat'), (r'^blo[ei]me', 'part/flower'), (r'^staem$', 'part/stalk'), (r'^uurtzsel$|^uegrichuurtzen$', 'part/root'), (r'^huisten$', 'med/cough'), (r'^harnes$', 'med/urine'), (r'^kruider$|^kreuther$|^kruoit$', 'part/herb'),
 (r'^gebluit$|^bluoet$|^bloet$|^pluott|^geplüt$', 'med/blood'), (r'^muoi(tt|d|t)er$|^moeder$', 'med/womb'), (r'^mu?ondt$', 'med/mouth'), (r'^haufft$|^hoeufft$|^houfde$', 'med/head'), (r'^antl[uü]tz?s?$', 'med/face'), (r'^naszlocher$', 'med/nose'), (r'^gesuol|^geschuol|^geschuil', 'med/swelling'), (r'^uergiffti|^fenin$', 'med/poison'), (r'^fallende$|^epilencian$', 'med/falling-sickness'), (r'^podagran$', 'med/gout'),
 (r'^slaeff$|^schlauffen$', 'med/sleep'), (r'^maghen$', 'med/stomach'), (r'^fuo?issen$|^fuissz$', 'med/foot'), (r'^miltze$', 'med/spleen'), (r'^tzant$|^tzentde$', 'med/tooth'), (r'^luongen$', 'med/lung'), (r'^geilsucht|^gelsucht', 'med/jaundice'), (r'^dar[e]?m(e)?$', 'med/bowel'), (r'^affteren$', 'med/anus'), (r'^blautter$', 'med/pustule'), (r'^geduirret$|^dörr$', 'prep/Dry'), (r'^(ge|uer)?müsch|^uermisch$|^gemengt$', 'prep/Combine ingredients'), (r'^stois|^gestesst$', 'prep/Divide solids'), (r'^haur$', 'med/hair'), (r'^neru', 'med/nerves'), (r'^flegma', 'med/phlegm')]]
def spell(t):
    for a, b in SPELL:
        if a.search(t): return [x for x in b if x]
    return []
assert all(x in G.P104 for _, b in SPELL for x in b if x) and all(x in G.P104 for v in M.values() for x in v)
def tag(k):
    """list of (token id, [concepts], context)"""
    R = rows(k); L = [l if l or p.startswith('FM') else FILL.get(norm(a or d), '') for _, d, a, l, p in R]; T = [norm(a or d) for _, d, a, _, _ in R]; out = []
    for i, ((tid, d, a, l0, p), l, t) in enumerate(zip(R, L, T)):
        if re.match(r'm[ea]n?stru', t): out.append((tid, ['med/menses'], i)); continue
        if p.startswith('FM'): continue
        g = M.get(l, []) if l else (G.TOK.get((d or '').lower(), []) or spell(t)); pv = L[max(0, i - 6):i]
        if l == 'salben' and (p.startswith('N') or re.match(r'sal[bu]e?n?$', t)): g = []                     # the noun, a salve
        if l in ('haut',) and t == 'haut' and k in ('F120', 'F116'): g = []                                   # Swabian haut = has
        if l == 'kalt' and t in ('kal', 'kale'): g = []                                                       # bald
        if l in ('nehmen', 'einnehmen') and re.match(r'(be|uer)n', t): g = []                                # takes away
        if g == ['admin/wash'] and k == 'F167' and not re.match(r'ge|uasch', t): g = []                       # Ripuarian weschet = grows
        if g == ['med/womb'] and any(x.startswith('gott') for x in T[i + 1:i + 3]): g = []
        if l == 'sucht': g = ['med/falling-sickness'] if 'fallen' in L[max(0, i - 2):i] else ['med/menses'] if 'frau' in pv else []
        if l == 'zeit': g = ['med/menses'] if 'frau' in pv and any(z in ('irer', 'ire', 'ir', 'irre') for z in T[max(0, i - 3):i]) else []
        if l == 'mutter': g = [] if 'gott' in L[i + 1:i + 3] or any(x.startswith('gott') for x in T[i + 1:i + 3]) or {'hund', 'vater', 'maria'} & set(L[max(0, i - 4):i + 4]) else ['med/womb']
        if l == 'beiszen': g = ['prep/Soak or extract'] if re.match(r'(ge)?bei', t) and k == 'F205' or t.startswith(('gebei', 'gebai')) else ['med/bite'] if t.startswith('ge') and not {'ab', 'abe'} & set(T[max(0, i - 2):i]) else []
        if l == 'speien' and {'blut', 'geblüt'} & set(L[max(0, i - 4):i]): g = ['med/coughing-blood']
        if l == 'brechen': g = ['med/vomiting'] if any(x.startswith('obenu') for x in T[i + 1:i + 3]) else []
        if l in ('kind', 'kindel') and i and T[i - 1] in ('dot', 'dod', 'doit', 'tot', 'doet', 'tod', 'tott', 'todt'): g = ['med/abortive']
        if g: out.append((tid, g, i))
    return out, R, T, L
def entries(k, size=34):
    """title-marked units where the source marks them (Gart, both wound books); else runs of 34 tags, the Gart's mean"""
    out, R, *_ = tag(k); pos = {}
    for j, x in enumerate(D[k]['tokens']): pos.setdefault(x[0], j)
    ti = [tuple(pos[a] for a in (r.split('..') + [r])[:2]) for n, r in D[k]['shift'] if n == 'title'] if k in ('F205', 'F120', 'F292') else []
    if ti:
        E = [[] for _ in range(len(ti) + 1)]; j = 0
        for tid, g, _ in out:
            q = pos[tid]
            while j < len(ti) and q >= ti[j][0]: j += 1
            if j and q <= ti[j - 1][1]: continue          # headings are not text
            E[j] += g
        return [(k, i, e) for i, e in enumerate(E) if e]
    f = [x for _, g, _ in out for x in g]; return [(k, i, f[i:i + size]) for i in range(0, len(f), size)]
if __name__ == '__main__':
    import numpy as np, random
    P = sorted(G.P104); rk = lambda c: np.argsort(np.argsort([c[p] for p in P])); LA = G.latin(); lc = collections.Counter(x for *_, e in LA for x in e); C = {}
    print('book | words | tags | share | units | concepts used | evenness (equal concepts) | same twice running | rank agreement with all Latin | no dictionary form (not Latin words)')
    def show(n, E, words=0, miss=0):
        c = collections.Counter(x for *_, e in E for x in e); N = sum(c.values()); C[n] = c; print(f"{n:26s} {words:6d} {N:5d} {N/words if words else 0:6.1%} {len(E):4d} {len(c):4d} {1/sum((v/N)**2 for v in c.values()):5.1f} {sum(a==b for *_,e in E for a,b in zip(e,e[1:]))/N:6.1%} {np.corrcoef(rk(c), rk(lc))[0,1]:.3f} {miss:6.1%}  {[(k.split('/')[1][:9], round(v/N*100,1)) for k, v in c.most_common(7)]}")
    for s in ('silvatico', 'verse'): show('LATIN ' + s, [x for x in LA if x[0] == s], sum(len(e) for e in G.H['texts'][s].values()))
    for k, n in BOOKS.items(): _, R, T, L = tag(k); show(n, entries(k), len(R), sum(not l and not r[4].startswith('FM') for l, r in zip(L, R)) / len(R))
    random.seed(78)
    for k in ('F167', 'F120', 'F292', 'F073'):
        o, R, T, L = tag(k); print('\n', BOOKS[k]); [print('  ', '+'.join(x.split('/')[1] for x in g), '|', ' '.join(r[1] for r in R[max(0, i - 4):i]), '[' + R[i][1] + ']', ' '.join(r[1] for r in R[i + 1:i + 4])) for _, g, i in random.sample(o, 25)]
    U = collections.Counter(R[i][2].lower() for k in ('F167', 'F120', 'F292') for _, R, T, L in [tag(k)] for i in range(len(R)) if not L[i] and not R[i][4].startswith('FM')); print('\nstill untagged and without form:', U.most_common(160))
