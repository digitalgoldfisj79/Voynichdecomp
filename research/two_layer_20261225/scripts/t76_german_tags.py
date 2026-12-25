"""T76 step 0: tag the 1485 Mainz Gart (ReF F205) with the same 104 concepts, by dictionary form and meaning. No Voynich text is opened and no score is seen here."""
import json, gzip, collections, pickle, sys
B = '/home/claude/fresh_20261223/'
H = json.load(open(B + 'ext_slots/input/historical.json')); P104 = set(H['p104'])
BADLAT = set('capitulo capitulum capitula capituli faciens faciet facientibus faciente facientem uocitamꝰ uocitat uocitatꝰ splendidum splendens lubricare'.split())  # chapter, making, called, shining, make slippery
M = {}
def add(tags, words):
    for w in words.split(): M[w] = tags.split('+')
F = lambda s: s
add('part/leaf', 'blatt buchsbaumblatt kohlblatt kolenblatt kürbiszblatt mandelbaumblatt mulberenblatt qwiddenbaumblatt nuszlaub')
add('part/root', 'wurzel wurz eppichwurzel fenchelwurzel kerbelwurzel swertelnwurzel')
add('part/seed', 'same bilsensame fenchelsammen hanfsame leinsamen magsame rautensame senffsame wegbreitsamen')
add('part/juice', 'saft brambernsaft byngelkrutsaft endiviensaft fenchelsamensaft hanfkrautsaft hirzungsaft hußwuortzsaft isopsaft koriandersaft kürbiszsaft liquiriciensaft nuszläufensaft rautensaft schelwuortzsaft selbensaft sonnenwirbelsaft wegbreitesaft wermutsaft')
add('part/flower', 'blume kamillenblume lavendelblume rutenblume kornblume rittersblume muscatenblume muskatblume')
add('part/fruit', 'frucht'); add('part/herb', 'kraut kräuter'); add('part/branch', 'ast'); add('part/stalk', 'stengel stamm stiel fenchelstamm'); add('part/shoot', 'spitze')
add('prep/Cook or decoct', 'sieden einsieden kochen'); add('prep/Combine ingredients', 'mischen vermischen vermengen mengen untermischen'); add('prep/Divide solids', 'stoszen einstoszen zuostoszen pulvern pulver zerreiben reiben zerknischen zerknisten zerknüssen krebsaugenpulver')
add('prep/Dry', 'dorren dörren trocknen getrocknen austrocknen verdorren'); add('prep/Soak or extract', 'beizen abseihen seihen auspressen pressen netzen nätzen')
add('admin/drink', 'trinken eintrinken trank drank'); add('admin/eat', 'essen kost'); add('admin/chew', 'kauen'); add('admin/apply', 'legen'); add('admin/poultice', 'pflaster ziehpflaster'); add('admin/smear', 'schmieren streichen bestreichen umstreichen salben')
add('admin/smell', 'riechen rauchen'); add('admin/fumigate', 'rauch'); add('admin/foment', 'bewen'); add('admin/insert', 'clistier klystier kristier rückmeiszel'); add('admin/give', 'geben eingeben'); add('admin/take', 'nutzen nehmen einnehmen')
add('med/heat', 'heisz hitze hitzig warm wärme'); add('med/cold', 'kalt kälte'); add('med/humour', 'feuchtung feuchtigkeit'); add('med/blood', 'blut geblüt geblut'); add('med/head', 'haupt'); add('med/head+med/pain', 'hauptweh heubtwehthum')
add('med/pain', 'schmerz schmerzen weh wehthum pein'); add('med/abdomen', 'bauch'); add('med/stomach', 'magen'); add('med/ulcer', 'geschwür'); add('med/swelling', 'geschwulst zerschwellen zuschwellen'); add('med/wound', 'wunde verwunden'); add('med/bite', 'bisz')
add('med/poison', 'giftig vergiftig'); add('med/fever', 'fieber'); add('med/worms', 'wurm spulwurm haarwurm'); add('med/cough', 'husten'); add('med/mouth', 'mund maul'); add('med/ear', 'ohr'); add('med/spleen', 'milz'); add('med/abscess', 'apostem'); add('med/bile', 'cholera galle')
add('med/kidney', 'niere'); add('med/liver', 'leber lebersüchtig'); add('med/tongue', 'zunge'); add('med/digestion', 'dauen verdauen dauung'); add('med/stone', 'stein steinlein'); add('med/sight', 'gesicht'); add('med/phlegm', 'flegma schleim'); add('med/sleep', 'schlafen'); add('med/nose', 'nase nasenloch')
add('med/bladder', 'blase'); add('med/tooth', 'zahn'); add('med/tooth+med/pain', 'zahnweh zähnewehtum'); add('med/chest', 'brust'); add('med/snake', 'schlange'); add('med/lung', 'lunge lungensiechtig'); add('med/child', 'kind'); add('med/face', 'antlitz angesicht'); add('med/hair', 'haar härlein')
add('med/burn', 'brand verbrennen'); add('med/bowel', 'darm gedarm gedärm'); add('med/griping', 'darmgegicht'); add('med/dropsy', 'wassersucht wassersüchtig'); add('med/gout', 'gegicht'); add('med/heart', 'herz'); add('med/wind', 'wind'); add('med/female', 'frau'); add('med/abortive', 'totgeburt')
add('med/jaundice', 'gelbsucht gelbsüchtig'); add('med/skin', 'haut'); add('med/spots', 'fleck gryntenfleck'); add('med/scabies', 'räudig räudigkeit'); add('med/leprosy', 'aussetzig aussetzigkeit'); add('med/voice', 'stimme'); add('med/anus', 'after'); add('med/dog', 'hund'); add('med/foot', 'fusz')
add('med/foot+med/pain', 'fuszwehtum'); add('med/coughing-blood', 'blutspeien'); add('med/pustule', 'blatter'); add('med/intoxication', 'trunkenheit'); add('med/asthma', 'keichen keuchen'); add('med/eye', 'auge'); add('med/eye+med/pain', 'augenwehtum'); add('med/urine', 'harmen harnen harn seich'); add('med/sting-blow', 'schlag')
# words the ReF left without a dictionary form
TOK = {}
for t, ws in {'med/poison': 'gifft vergifft', 'part/juice': 'nüssleuffensafft', 'admin/smear': 'smieren smiere schmiere', 'admin/eat': 'spyse spysen', 'admin/drink': 'drencke', 'med/scabies': 'grynt rudig rudigen', 'med/ulcer': 'schwern', 'prep/Divide solids': 'puluerisiere puluerisieren stoisz', 'med/sleep': 'schleff schlafen schleffe', 'med/heart': '', 'med/griping': 'krymmen', 'admin/take': 'nymmet neme nutzt', 'med/itch': 'iucket', 'med/face': 'antlitz', 'med/humour': 'feuchtüng', 'med/gout': 'gichtigen', 'med/blood': 'gebluͦtes', 'med/skin': 'hutt hutte', 'med/heat': '', 'med/bile': 'coleram ochsengalle', 'part/stalk': '', 'admin/foment': ''}.items():
    for w in ws.split(): TOK[w] = [t]
STRICT_OUT = {'nutzen', 'nehmen', 'legen', 'feuchtung', 'feuchtigkeit', 'rauchen', 'kost', 'wurz', 'stein', 'mutter'}
assert all(t in P104 for v in list(M.values()) + list(TOK.values()) for t in v), [t for v in M.values() for t in v if t not in P104]
def tag(r, strict=False):
    T, L, P = r['tokens_exact'], [(x or '').strip() for x in r['lemmas']], [(x or '') for x in r['pos_tags']]; out = []
    for i, (t, l, p) in enumerate(zip(T, L, P)):
        if 'FM' in p: continue                                   # Latin words standing in the German text
        nx, pv = L[i + 1:i + 3], L[max(0, i - 4):i]
        g = M.get(l, []) if l else TOK.get(t, [])
        if strict and l in STRICT_OUT: g = []
        if l == 'sucht': g = ['med/falling-sickness'] if 'fallen' in L[max(0, i - 2):i] else ['med/menses'] if 'frau' in L[max(0, i - 6):i] else []
        if l == 'zeit' and 'frau' in L[max(0, i - 6):i] and any(z in T[max(0, i - 3):i] for z in ('irer', 'yre', 'yr', 'ir', 'ihrer')): g = ['med/menses']
        if l == 'mutter' and not strict and not ({'gott'} & set(nx)) and not ({'hund'} & set(pv)) and not any(x.startswith('gott') for x in T[i + 1:i + 3]): g = ['med/womb']
        if l == 'beiszen': g = ['med/bite'] if t in ('gebissen', 'gebyssen') and not any(x in ('ab', 'abe') for x in T[max(0, i - 2):i]) else ['prep/Soak or extract'] if t in ('beyssen', 'beyss', 'gebeysset') else []
        if l == 'speien' and any(x in ('blut', 'geblüt') for x in pv): g = ['med/coughing-blood']
        if l == 'brechen' and any(x.startswith('obenv') for x in T[i + 1:i + 3]): g = ['med/vomiting']
        if l == 'kind' and T[i - 1] in ('dot', 'dod', 'doit', 'tot'): g = ['med/abortive']
        if l == 'gesicht' and False: g = []
        out += g
    return out
def german(strict=False): return [('gart', r['unit_id'], tag(r, strict)) for r in map(json.loads, gzip.open(B + 'ext_geo_de/a/F205.jsonl.gz', 'rt'))]
def latin(fix=True): return [(s, k, [t for w, t in e if t in P104 and not (fix and w in BADLAT)]) for s, E in H['texts'].items() for k, e in E.items()]
if __name__ == '__main__':
    n = sum(r['n_tokens'] for r in map(json.loads, gzip.open(B + 'ext_geo_de/a/F205.jsonl.gz', 'rt'))); D = {}
    for nm, E in (('Latin as used so far', latin(False)), ('Latin corrected', latin()), ('German', german()), ('German strict', german(True))):
        c = collections.Counter(x for *_, e in E for x in e); N = sum(c.values()); D[nm] = c; v = sorted(c.values(), reverse=True)
        print(f"{nm:22s} entries {len(E)} tagged {N} concepts used {len(c)} | commonest {v[0]/N:.1%} top 20 {sum(v[:20])/N:.1%} | same concept twice running {sum(a==b for *_,e in E for a,b in zip(e,e[1:]))/N:.1%} | {[(k.split('/')[1],round(x/N*100,1)) for k,x in c.most_common(12)]}")
    print('German words', n, 'share tagged', round(sum(D['German'].values()) / n, 3), '| missing in German:', sorted(P104 - set(D['German'])))
    import numpy as np
    a, b = [np.array([D[k][p] for p in sorted(P104)], float) for k in ('Latin corrected', 'German')]; rk = lambda x: np.argsort(np.argsort(x)); print('rank agreement of concept frequencies, Latin with German', round(np.corrcoef(rk(a), rk(b))[0, 1], 3))
    lab = collections.defaultdict(collections.Counter)
    for s, k, e in latin(): lab[s].update(e)
    c = [np.array([lab[s][p] for p in sorted(P104)], float) for s in ('silvatico', 'verse')]; print('Silvaticus with verse herbal', round(np.corrcoef(rk(c[0]), rk(c[1]))[0, 1], 3))
