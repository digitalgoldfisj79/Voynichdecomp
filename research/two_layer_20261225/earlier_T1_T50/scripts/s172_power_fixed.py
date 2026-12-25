"""T29 power, corrected base: interior vords shuffled over the whole page, so that neither PLACE nor ROOM carries anything of the real herbal A before the fill is planted.  Usage: python3 s172_power_fixed.py"""
import sys; sys.argv = ['x', 'none']; exec(compile(open('/home/claude/scripts/s171_entry_fill_real.py').read().rsplit("if __name__ ==", 1)[0], "s171", "exec"), globals())
def shuffle_page(pages, rg):
    out = []
    for p in pages:
        I = [w for l in p if len(l) > 2 for w in l[1:-1]]; I = [I[i] for i in rg.permutation(len(I))]; j = 0; q = []
        for l in p:
            if len(l) > 2: q.append([l[0]] + I[j:j + len(l) - 2] + [l[-1]]); j += len(l) - 2
            else: q.append(list(l))
        out.append(q)
    return out
P, last, U, _ = herbalA('ZLZB'); rg = np.random.default_rng(172); OUT = {}
r = [measure(shuffle_page(P, rg), U, last) for _ in range(200)]; print('nothing planted: mean and SD of z', {k: (round(float(np.mean([q[k][2] for q in r])), 2), round(float(np.std([q[k][2] for q in r])), 2)) for k in ('PLACE STOCK', 'PLACE COPY', 'ROOM STOCK', 'ROOM COPY')}); OUT['none'] = {k: [q[k][2] for q in r] for k in KEYS}
for kind in ('stock', 'copy'):
    for share in (1.0, .5, .3, .2, .1):
        r = [measure(fill(shuffle_page(P, rg), rg, kind, share, 'late', U), U, last) for _ in range(200 if share == .5 else 60)]; m = 'STOCK' if kind == 'stock' else 'COPY'; OUT[f'{kind} {share}'] = {k: [q[k][2] for q in r] for k in KEYS}
        print(f'{kind} fill in {share:.0%} of lines: ' + ' | '.join(f'{t} {m} mean {np.mean([q[f"{t} {m}"][2] for q in r]):+.1f} SD, found {np.mean([q[f"{t} {m}"][2] >= 3 for q in r]):.0%}, effect {np.mean([q[f"{t} {m}"][0] for q in r]):+.4f}' for t in ('PLACE', 'ROOM')))
json.dump(OUT, open('work/T29_power_fixed.json', 'w'))
