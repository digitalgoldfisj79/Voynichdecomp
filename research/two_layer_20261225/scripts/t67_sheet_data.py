"""T67: data for the one-page hand trial. Tables are those of the tested present build (leaves counted from B herbal half A, used to write half B)."""
import sys, json
_s = open('/home/claude/fresh_20261223/scripts/t65_leaf_reuse.py').read().split("\nif JB == 'dev':")[0]; sys.argv = ['x', 'none']; exec(_s)
l1, l2 = leaves2(S['A'], PL, 'K2', 'S11')
SHORT = {'prep/Cook or decoct': 'cook', 'prep/Combine ingredients': 'mix', 'prep/Divide solids': 'grind', 'prep/Dry': 'dry', 'prep/Soak or extract': 'soak', 'med/coughing-blood': 'coughs blood', 'med/falling-sickness': 'epilepsy', 'med/sting-blow': 'sting', 'med/intoxication': 'drunkenness', 'med/abortive': 'abortion'}
nm = lambda p: SHORT.get(p, p.split('/')[1].replace('-', ' '))
names = {p: nm(p) for p in PL}; assert len(set(names.values())) == 104, [k for k, c in collections.Counter(names.values()).items() if c > 1]
c = collections.Counter(x for *_, e in ENT for x in stream(e, P104, set())); top = PL[:20]
ent = [stream(e, P104, set()) for s, k, e in ENT if s == 'verse' and k == 'Rosa'][0]
def one(prev, pf, first, para, prop, d):
    s = l1[prop]
    if d[0] == d[1] and d[0] <= 3 and pf is not None: return pf, s, 'repeat'
    return l2[(row_of(prev, first, para), KIND['K2'](s))][(sum(d),)], s, 'table'
ex, prev, pf = [], None, None
for i, (p, d) in enumerate([('part/root', (3, 4)), ('prep/Cook or decoct', (4, 1)), ('admin/drink', (2, 2)), ('part/leaf', (5, 3))]):
    f, s, how = one(prev, pf, i == 0, False, p, d); prev, pf = f + s, f; assert split(prev) == (f, s); ex.append([names[p], d, f, s, prev, how])
bad = [(k, f, s) for (k, q), r in l2.items() for f in r.values() for s in l1.values() if KIND['K2'](s) == q and split(f + s) != (f, s)]
D = dict(top=[[names[p], l1[p]] for p in top], rest=sorted([names[p], l1[p]] for p in PL[20:]), fronts={f'{r}|{q}': [l2[(r, q)][(t,)] for t in range(2, 13)] for r in ROWS7 for q in KINDS['K2']}, passage=[names[p] for p in ent], signs=[l1[p] for p in ent], example=ex, top_share=sum(c[p] for p in top) / sum(c.values()))
json.dump(D, open('/home/claude/fresh_20261223/work/t67_sheet.json', 'w'), ensure_ascii=False, indent=1)
print('misreadable front+sign pairs:', len(bad), 'of', sum(len(l1) // 1 for _ in l2)); print(ex); print(len(ent), D['passage']); print(D['signs']); print('in top 20:', np.mean([x in top for x in ent])); print('longest', sorted(((len(a) + len(b), a, b) for a, b in D['top'] + D['rest']), reverse=True)[:6])
