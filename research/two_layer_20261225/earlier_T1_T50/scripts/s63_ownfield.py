"""T8-F (descriptive): the opener against the other fields of its OWN vord, beside the opener against the previous vord's ending block.
Same parse, lists and shuffles as s57_follows.py (its head is loaded unchanged).   Usage: python3 -I s63_ownfield.py OUTJSON"""
import sys, json
OUT = sys.argv[1]
src = open('scripts/s57_follows.py').read().split("\nV = arrays(")[0]; sys.argv = ['s57', '/dev/null']; ns = {'__name__': 'F'}; exec(compile(src, 's57_head', 'exec'), ns)
np, L, arrays, mi, within, FIELDS, NAMES = (ns[k] for k in ('np', 'L', 'arrays', 'mi', 'within', 'FIELDS', 'NAMES'))
def own(D, seed, B=200):
    rng = np.random.default_rng(seed); page, place, prev, X = D['page'], D['place'], D['prev'], D['X']; gp = page * 4 + place; o = X[:, FIELDS[0]]; out = {}
    rest = np.unique(X[:, FIELDS[1:]], axis=0, return_inverse=True)[1].ravel(); idx = np.where(prev >= 0)[0]; pi = prev[idx]; E = X[:, FIELDS[-1]]
    cell = lambda r, nl: dict(bits=round(r, 4), excess=round(r - float(np.mean(nl)), 4), z=round((r - float(np.mean(nl))) / float(np.std(nl, ddof=1)), 1))
    for nm, y in [('own ' + NAMES[s], X[:, s]) for s in FIELDS[1:]] + [('rest of own vord, whole', rest)]: out[nm] = cell(mi(o, y), [mi(within(o, gp, rng), y) for _ in range(B)])
    nl = []
    for _ in range(B): s_ = within(o, gp, rng); nl.append(mi(s_[idx], E[pi]))
    out['ending block of the vord before'] = cell(mi(o[idx], E[pi]), nl); return out
res = dict(vms=own(arrays(L.vms_pages(L.sections()['herbal A'])), 20268900), generator=[])
for k in (1, 2, 3, 4, 5): res['generator'].append(own(arrays(L.ts_pages(f'work/timm_herbal/herbal_selfcite_seed{k}.txt', True)[0]), 20268900 + k))
for nm, c in res['vms'].items():
    g = [x[nm]['excess'] for x in res['generator']]; print(f"opener against {nm:34s} | manuscript {c['excess']:+.4f} bits (z {c['z']:+.1f}) | generator {np.mean(g):+.4f} (SD {np.std(g, ddof=1):.4f})")
json.dump(res, open(OUT, 'w'), indent=1)
