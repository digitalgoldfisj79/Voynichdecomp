"""T77: T76 with the rule: same concept again straight away is not written again (arms ending +nd)"""
import sys
ARM76 = sys.argv[1]
exec(open('/home/claude/fresh_20261223/scripts/t74_two_cols.py').read().split("os.makedirs(BASE + 'work/t74_txt'")[0])
import importlib.util
_sp = importlib.util.spec_from_file_location('gtags', BASE + 'scripts/t76_german_tags.py'); GT = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(GT)
LAT, OLD, GER, GST = GT.latin(), GT.latin(False), GT.german(), GT.german(True); NG = sum(len(e) for *_, e in GER); ALLC = sorted(P104)
def order(E):
    c = collections.Counter(x for *_, e in E for x in e); return sorted(ALLC, key=lambda k: (-c[k], k))
def rand_src(w, n=8200):
    its = rng.choices(list(w), weights=list(w.values()), k=n); return [('x', i, its[i:i + 40]) for i in range(0, n, 40)]
def source(a):
    """entries and the order of table 1"""
    if a == 'latin_match':
        e, n = [], 0
        for x in rng.sample(LAT, len(LAT)):
            e.append(x); n += len(x[2])
            if n >= NG: break
        return e, order(e)
    if a == 'flat': e = rand_src({k: 1 for k in ALLC}); return e, order(e)
    if a == 'steep': c = collections.Counter(x for *_, q in LAT for x in q); e = rand_src({k: v * v for k, v in c.items()}); return e, order(e)
    e = {'latin': LAT, 'latin_old': OLD, 'silvatico': [x for x in LAT if x[0] == 'silvatico'], 'verse': [x for x in LAT if x[0] == 'verse'], 'german': GER, 'german_strict': GST, 'german_latkey': GER}[a]
    return e, order(LAT if a == 'german_latkey' else e)
def laps(L):
    need = sum(len(l) for _, ls in L for _, l in ls); its, out, j = [], [], 0
    while len(its) < need:
        for *_, e in rng.sample(SRC, len(SRC)):
            for x in e:
                if ARM76.endswith('+nd') and its and x == its[-1]: continue
                its.append(x)
    for _, ls in L: n = sum(len(l) for _, l in ls); out.append(its[j:j + n]); j += n
    return out
nd = lambda E: [(a, b, [x for i, x in enumerate(e) if i == 0 or x != e[i - 1]]) for a, b, e in E]
ARMS = 'latin_match german latin_match+nd german+nd latin+nd silvatico+nd verse+nd german_strict+nd'.split(); os.makedirs(BASE + 'work/t77_txt', exist_ok=True); out = []
for i in range(10):
    sd_ = 97000 + 1000 * ARMS.index(ARM76) + i; rng = random.Random(sd_); nr = np.random.default_rng(sd_); SRC, PL = source(ARM76.split("+")[0]); SRC, PL = nd(SRC) if ARM76.endswith("+nd") else SRC, PL
    W, rb, st, cz = build10(5, 6, 2); sc = score(W); sc.update({'read back': rb, 'cells': cz, 'tags in source': sum(len(e) for *_, e in SRC), 'entries': len(SRC), 'mean type length': np.mean([len(glyphs(w)) for w in {w for pg in W for l in pg for w in l if OK.fullmatch(w)}])}); out.append(sc)
    open(BASE + f"work/t77_txt/{ARM76} - {i:02d}.txt", 'w').write('\n'.join(' '.join(w for w in l if OK.fullmatch(w)) for pg in W for l in pg) + '\n')
pickle.dump(out, open(BASE + f'work/t77_{ARM76}.pkl', 'wb')); m = lambda k: np.mean([x[k] for x in out])
print(f"{ARM76:14s} read back {m('read back'):.1%} cells {m('cells'):.0f} | types {m('different vords in all'):5.0f} once {m('types seen once'):5.1%} top {m('commonest vord'):5.2%} top70 {m('70 commonest vords'):5.1%} per1000 {m('different per 1,000'):.3f} | place {m('place in line, first glyph'):.3f} join {m('last glyph to next first'):.3f} para {m('paragraph opens with tall sign'):.2f} long {m('long-range slope'):.3f}", flush=True)
