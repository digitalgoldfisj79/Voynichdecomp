"""T81: list length by how often the usual front is used. arm = L104|L150 : first die from which the usual front is used"""
import sys
ARM76, HV81 = (sys.argv[1].split(":") + ["5"])[:2]
exec(open('/home/claude/fresh_20261223/scripts/t74_two_cols.py').read().split("os.makedirs(BASE + 'work/t74_txt'")[0])
import importlib.util
_sp = importlib.util.spec_from_file_location('gtags', BASE + 'scripts/t79_lists.py'); GT = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(GT)
LATP = GT.LAT; CN = collections.Counter(x for *_, e in LATP for x in e); NT = sum(CN.values())
EXTRA = sorted((k for k in CN if k not in P104), key=lambda k: (-CN[k], k)); RARE = [k for k in EXTRA if CN[k] < .01 * NT]
LST = {'L104': sorted(P104), 'L130': sorted(P104) + RARE[:26], 'L150': sorted(P104) + RARE[:46], 'L176': sorted(P104) + EXTRA, 'own150': sorted(CN, key=lambda k: (-CN[k], k))[:150]}
def laps(L):
    need = sum(len(l) for _, ls in L for _, l in ls); its, out, j = [], [], 0
    while len(its) < need: its += [x for *_, e in rng.sample(SRC, len(SRC)) for x in e]
    for _, ls in L: n = sum(len(l) for _, l in ls); out.append(its[j:j + n]); j += n
    return out
_l10 = leaves10; BORROW = collections.Counter()
def leaves10(L, props, hv, tv, cols):
    """as T74; if the section's counted half has too few signs, the last lines take the commonest unused signs of the other sections' counted halves"""
    l1, l2, u2, nu = _l10(L, props, hv, tv, cols); miss = [q for q in props if q not in l1]
    if miss:
        k0, h0 = next((k, h) for k in SK for h in (0, 1) if HK[k][h] is L); c = collections.Counter(split(w)[1] for k in SK if k != k0 for _, ls in HK[k][h0] for _, l in ls for w in l if re.fullmatch(r'[a-wyz]+', w)); c.pop(None, None); used = set(l1.values())
        for q, g in zip(miss, [g for g, _ in sorted(c.items(), key=lambda x: (-x[1], x[0])) if g not in used]): l1[q] = g; BORROW[k0] += 1
    return l1, l2, u2, nu
if ARM76 == 'check':
    print('tags', NT, 'extra concepts', len(EXTRA), 'of them rare', len(RARE)); print('added for 150:', [(k.split('/')[1], CN[k]) for k in RARE[:46]], '\nleft out as common:', [(k.split('/')[1], CN[k]) for k in EXTRA if k not in RARE])
    for n, L in LST.items(): c = {k: CN[k] for k in L}; N = sum(c.values()); print(n, len(L), 'lines; share of tags on added lines', f"{sum(v for k, v in c.items() if k not in P104) / N:.1%}", 'top line', f"{max(c.values()) / N:.1%}")
    for k in SK:
        for h in (0, 1):
            c = collections.Counter(split(w)[1] for _, ls in HK[k][h] for _, l in ls for w in l if re.fullmatch(r'[a-wyz]+', w)); c.pop(None, None); v = sorted(c.values(), reverse=True); print(k, h, 'signs', len(c), 'uses at line 104, 130, 150, 176:', [v[i - 1] if len(v) >= i else None for i in (104, 130, 150, 176)])
    sys.exit()
ARMS = ['L150:4', 'L150:5', 'L104:4', 'L104:5']; os.makedirs(BASE + 'work/t81_txt', exist_ok=True); out = []; L = set(LST[ARM76]); SRC = [(a, b, [x for x in e if x in L]) for a, b, e in LATP]; PL = sorted(L, key=lambda k: (-CN[k], k))
for i in range(10):
    sd_ = 140000 + 1000 * ARMS.index(ARM76 + ':' + HV81) + i; rng = random.Random(sd_); nr = np.random.default_rng(sd_)
    W, rb, st, cz = build10(int(HV81), 6, 2); sc = score(W); sc.update({'read back': rb, 'cells': cz, 'usual share': st['head'] / st['vords'], 'mean type length': np.mean([len(glyphs(w)) for w in {w for pg in W for l in pg for w in l if OK.fullmatch(w)}])}); out.append(sc)
    open(BASE + f"work/t81_txt/{ARM76}_{HV81} - {i:02d}.txt", 'w').write('\n'.join(' '.join(w for w in l if OK.fullmatch(w)) for pg in W for l in pg) + '\n')
pickle.dump(out, open(BASE + f'work/t81_{ARM76}_{HV81}.pkl', 'wb')); m = lambda k: np.mean([x[k] for x in out])
print(f"{ARM76}_{HV81} read back {m('read back'):.1%} cells {m('cells'):.0f} | types {m('different vords in all'):5.0f} once {m('types seen once'):5.1%} top {m('commonest vord'):5.2%} top70 {m('70 commonest vords'):5.1%} per1000 {m('different per 1,000'):.3f} | place {m('place in line, first glyph'):.3f} join {m('last glyph to next first'):.3f} para {m('paragraph opens with tall sign'):.2f} long {m('long-range slope'):.3f} H1 {m('character entropy'):.3f} H2 {m('conditional entropy'):.3f} typelen {m('mean type length'):.2f} usual {m('usual share'):.1%}", flush=True)
