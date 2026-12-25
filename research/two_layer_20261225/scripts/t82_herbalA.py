"""T82: frozen T74 and T81 rules on herbal A. arg: plain | best | candidate"""
import sys
ARM82 = sys.argv[1]
exec(open('/home/claude/fresh_20261223/scripts/t82_a74.py').read().split("os.makedirs(BASE + 'work/t74_txt'")[0])
import importlib.util
_sp = importlib.util.spec_from_file_location('gtags', BASE + 'scripts/t79_lists.py'); GT = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(GT)
LATP = GT.LAT; CN = collections.Counter(x for *_, e in LATP for x in e); NT = sum(CN.values()); RARE = [k for k in sorted((k for k in CN if k not in P104), key=lambda k: (-CN[k], k)) if CN[k] < .01 * NT]
LST, HV, TV, CO = {'plain': (sorted(P104), 7, 7, 1), 'best': (sorted(P104), 5, 6, 2), 'candidate': (sorted(P104) + RARE[:46], 4, 6, 2)}[ARM82]
L_ = set(LST); SRC = [(a, b, [x for x in e if x in L_]) for a, b, e in LATP]; PL = sorted(L_, key=lambda k: (-CN[k], k))
def laps(L):
    need = sum(len(l) for _, ls in L for _, l in ls); its, out, j = [], [], 0
    while len(its) < need: its += [x for *_, e in rng.sample(SRC, len(SRC)) for x in e]
    for _, ls in L: n = sum(len(l) for _, l in ls); out.append(its[j:j + n]); j += n
    return out
os.makedirs(BASE + 'work/t82_txt', exist_ok=True); out = []; txt = lambda W: '\n'.join(' '.join(w for w in l if OK.fullmatch(w)) for pg in W for l in pg) + '\n'
ms = score(MSB); ms['mean type length'] = np.mean([len(glyphs(w)) for w in set(MSW)])
if ARM82 == 'plain': open(BASE + 'work/t82_txt/manuscript - 00.txt', 'w').write(txt(MSB)); pickle.dump([ms], open(BASE + 'work/t82_manuscript.pkl', 'wb'))
for i in range(10):
    sd_ = 150000 + 1000 * ['plain', 'best', 'candidate'].index(ARM82) + i; rng = random.Random(sd_); nr = np.random.default_rng(sd_)
    W, rb, st, cz = build10(HV, TV, CO); sc = score(W); sc.update({'read back': rb, 'cells': cz, 'usual share': st['head'] / st['vords'], 'double share': st['tail'] / st['vords'], 'mean type length': np.mean([len(glyphs(w)) for w in {w for pg in W for l in pg for w in l if OK.fullmatch(w)}])}); out.append(sc)
    open(BASE + f"work/t82_txt/{ARM82} - {i:02d}.txt", 'w').write(txt(W))
pickle.dump(out, open(BASE + f'work/t82_{ARM82}.pkl', 'wb')); print(ARM82, 'read back', np.mean([x['read back'] for x in out]), 'cells', np.mean([x['cells'] for x in out]), 'usual', round(np.mean([x['usual share'] for x in out]), 3), 'double', round(np.mean([x['double share'] for x in out]), 3))
