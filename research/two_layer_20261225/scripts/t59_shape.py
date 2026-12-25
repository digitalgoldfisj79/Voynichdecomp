"""T59 step 0b: shape of the list by herbal, and number of different signs available per half (a count only)."""
import sys, collections
sys.path.insert(0, '/home/claude/fresh_20261223/scripts')
from t59_herbal_list import *
from t58_split import *
T, p104 = load(); ent = [(s, k, e) for s, E in T.items() for k, e in E.items()]
RULE = [k for k in STRUCT if sum(any(W2S.get(w) == k and t is None for w, t in e) for *_, e in ent) >= len(ent) / 2 and all(any(W2S.get(w) == k and t is None for e in E.values() for w, t in e) for E in T.values())]
print('rule (half the entries, all five herbals):', len(RULE), RULE)
def shape(c): n = sum(c.values()); v = [x for _, x in c.most_common()]; return f"items {n:6d} kinds {len(c):3d} top1 {v[0]/n:.1%} top3 {sum(v[:3])/n:.1%} top10 {sum(v[:10])/n:.1%}"
for nm, st in (('properties only', []), ('with structural words', RULE)):
    print('\n' + nm); tot = collections.Counter()
    for s, E in T.items(): c = collections.Counter(x for e in E.values() for x in stream(e, set(p104), set(st))); tot += c; print(f'  {s:11s}', shape(c), [k for k, _ in c.most_common(5)])
    print(f"  {'all':11s}", shape(tot))
pages = parse(); A, B = halves_B(); by = lambda i, l: [f for f, p in pages.items() if p['I'] == i and p['L'] == l]
for nm, F in (('A', A), ('B', B), ('bath', by('B', 'B')), ('stars', by('S', 'B')), ('herbal A', by('H', 'A'))):
    S = {split(w)[1] for _, ls in layout(pages, F) for _, l in ls for w in l if re.fullmatch(r'[a-wyz]+', w)} - {None}; print(nm, 'pages', len(F), 'different signs', len(S))
