"""T78: T74 build fed from more German books, matched by number of tags"""
import sys
ARM76 = sys.argv[1]
exec(open('/home/claude/fresh_20261223/scripts/t74_two_cols.py').read().split("os.makedirs(BASE + 'work/t74_txt'")[0])
import importlib.util
_sp = importlib.util.spec_from_file_location('gtags', BASE + 'scripts/t78_tags.py'); GT = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(GT)
LAT = GT.G.latin(); BK = dict(gart='F205', herbal1511='F167', ulm='F120', pfalzpaint='F292', surgery='F073', health='F116', nature='F001'); ENTG = {n: GT.entries(k) for n, k in BK.items()}; ALLC = sorted(P104)
def order(E):
    c = collections.Counter(x for *_, e in E for x in e); return sorted(ALLC, key=lambda k: (-c[k], k))
def rand_src(w, n=8200):
    its = rng.choices(list(w), weights=list(w.values()), k=n); return [('x', i, its[i:i + 40]) for i in range(0, n, 40)]
def source(a):
    """random units of the book up to the size of the arm; table 1 made from those units"""
    n = a[:-2] if a.endswith('_s') else a; size = 2380 if a in ('latin', 'silvatico', 'verse', 'gart', 'herbal1511') else 1095
    pool = LAT if n == 'latin' else [x for x in LAT if x[0] == n] if n in ('silvatico', 'verse') else ENTG[n]; e, k = [], 0
    for x in rng.sample(pool, len(pool)):
        if k >= size: break
        e.append((x[0], x[1], x[2][:size - k])); k += len(e[-1][2])
    return e, order(e)
def laps(L):
    need = sum(len(l) for _, ls in L for _, l in ls); its, out, j = [], [], 0
    while len(its) < need: its += [x for *_, e in rng.sample(SRC, len(SRC)) for x in e]
    for _, ls in L: n = sum(len(l) for _, l in ls); out.append(its[j:j + n]); j += n
    return out
ARMS = 'latin silvatico verse gart herbal1511 latin_s gart_s ulm pfalzpaint surgery health nature'.split(); os.makedirs(BASE + 'work/t78_txt', exist_ok=True); out = []
for i in range(10):
    sd_ = 98000 + 1000 * ARMS.index(ARM76) + i; rng = random.Random(sd_); nr = np.random.default_rng(sd_); SRC, PL = source(ARM76)
    W, rb, st, cz = build10(5, 6, 2); sc = score(W); sc.update({'read back': rb, 'cells': cz, 'tags in source': sum(len(e) for *_, e in SRC), 'entries': len(SRC), 'mean type length': np.mean([len(glyphs(w)) for w in {w for pg in W for l in pg for w in l if OK.fullmatch(w)}])}); out.append(sc)
    open(BASE + f"work/t78_txt/{ARM76} - {i:02d}.txt", 'w').write('\n'.join(' '.join(w for w in l if OK.fullmatch(w)) for pg in W for l in pg) + '\n')
pickle.dump(out, open(BASE + f'work/t78_{ARM76}.pkl', 'wb')); m = lambda k: np.mean([x[k] for x in out])
print(f"{ARM76:14s} read back {m('read back'):.1%} cells {m('cells'):.0f} | types {m('different vords in all'):5.0f} once {m('types seen once'):5.1%} top {m('commonest vord'):5.2%} top70 {m('70 commonest vords'):5.1%} per1000 {m('different per 1,000'):.3f} | place {m('place in line, first glyph'):.3f} join {m('last glyph to next first'):.3f} para {m('paragraph opens with tall sign'):.2f} long {m('long-range slope'):.3f}", flush=True)
