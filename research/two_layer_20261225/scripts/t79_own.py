"""T79: T74 build, each source with the old list or its own list of 104 (arms ending +own)"""
import sys
ARM76 = sys.argv[1]
exec(open('/home/claude/fresh_20261223/scripts/t74_two_cols.py').read().split("os.makedirs(BASE + 'work/t74_txt'")[0])
import importlib.util
_sp = importlib.util.spec_from_file_location('gtags', BASE + 'scripts/t79_lists.py'); GT = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(GT)
FULL = GT.FULL
def order(E, L):
    c = collections.Counter(x for *_, e in E for x in e); return sorted(L, key=lambda k: (-c[k], k))
def source(a):
    """random units of the book up to 2,380 tags on the list; table 1 made from those units"""
    n, o = a.split('+')[0], a.endswith('+own'); L = GT.own(FULL[n]) if o else sorted(P104); pool = [x for x in GT.cut(FULL[n], L) if x[2]]; e, k = [], 0
    for x in rng.sample(pool, len(pool)):
        if k >= 2380: break
        e.append((x[0], x[1], x[2][:2380 - k])); k += len(e[-1][2])
    return e, order(e, L)
def laps(L):
    need = sum(len(l) for _, ls in L for _, l in ls); its, out, j = [], [], 0
    while len(its) < need: its += [x for *_, e in rng.sample(SRC, len(SRC)) for x in e]
    for _, ls in L: n = sum(len(l) for _, l in ls); out.append(its[j:j + n]); j += n
    return out
ARMS = 'silvatico verse gart herbal1511 latin silvatico+own verse+own gart+own herbal1511+own latin+own'.split(); os.makedirs(BASE + 'work/t79_txt', exist_ok=True); out = []
for i in range(10):
    sd_ = 110000 + 1000 * ARMS.index(ARM76) + i; rng = random.Random(sd_); nr = np.random.default_rng(sd_); SRC, PL = source(ARM76)
    W, rb, st, cz = build10(5, 6, 2); sc = score(W); sc.update({'read back': rb, 'cells': cz, 'tags in source': sum(len(e) for *_, e in SRC), 'entries': len(SRC), 'mean type length': np.mean([len(glyphs(w)) for w in {w for pg in W for l in pg for w in l if OK.fullmatch(w)}])}); out.append(sc)
    open(BASE + f"work/t79_txt/{ARM76} - {i:02d}.txt", 'w').write('\n'.join(' '.join(w for w in l if OK.fullmatch(w)) for pg in W for l in pg) + '\n')
pickle.dump(out, open(BASE + f'work/t79_{ARM76}.pkl', 'wb')); m = lambda k: np.mean([x[k] for x in out])
print(f"{ARM76:14s} read back {m('read back'):.1%} cells {m('cells'):.0f} | types {m('different vords in all'):5.0f} once {m('types seen once'):5.1%} top {m('commonest vord'):5.2%} top70 {m('70 commonest vords'):5.1%} per1000 {m('different per 1,000'):.3f} | place {m('place in line, first glyph'):.3f} join {m('last glyph to next first'):.3f} para {m('paragraph opens with tall sign'):.2f} long {m('long-range slope'):.3f}", flush=True)
