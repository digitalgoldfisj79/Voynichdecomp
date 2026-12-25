"""T75: data for the two-sided hand-trial sheet, T74 rules (usual front in two columns, double front). Tables from B herbal half A, as the first sheet."""
import sys, json
exec(open('/home/claude/fresh_20261223/scripts/t74_two_cols.py').read().split("os.makedirs(BASE + 'work/t74_txt'")[0])
l1, l2, u2, nu = leaves10(S['A'], PL, 5, 6, 2)
D0 = json.load(open(BASE + 'work/t67_sheet.json')); names = {}
for nm, sg in D0['top'] + D0['rest']: names[sg] = nm
items = [(names[s], s, u2.get((s, True), ''), u2.get((s, False), '')) for p, s in l1.items()]
fr_all = {v for r in l2.values() for v in r.values()} | set(u2.values())
bad = [(a, b, s) for a in {v for r in l2.values() for v in r.values()} for b in fr_all if b for s in l1.values() if split(a + b + s) != (a + b, s)]
print('items', len(items), '| usual after y', sum(1 for x in items if x[2]), '| otherwise', sum(1 for x in items if x[3]), '| table 2 cells', sum(len(r) for r in l2.values()), '| double-front combinations that would not read back:', len(bad), bad[:5])
json.dump({'top': items[:20], 'rest': sorted(items[20:]), 'fronts': {f'{r}|{q}': [l2[(r, q)][(t,)] for t in range(2, 13)] for r in ROWS7 for q in KINDS['K2']}, 'passage': D0['passage']}, open(BASE + 'work/t75_sheet.json', 'w'), ensure_ascii=False, indent=1)
print([x for x in items[:20]])
