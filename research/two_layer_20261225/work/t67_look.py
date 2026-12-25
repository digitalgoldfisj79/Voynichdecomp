import sys
_s = open('/home/claude/fresh_20261223/scripts/t65_leaf_reuse.py').read().split("\nif JB == 'dev':")[0]; sys.argv = ['x', 'none']; exec(_s)
l1, l2 = leaves2(S['A'], PL, 'K2', 'S11')
print(len(PL), len(l1)); print([(p, s) for p, s in l1.items()])
for k, v in l2.items(): print(k, [v[(t,)] for t in range(2, 13)])
print(type(ENT), len(ENT), type(ENT[0])); print(str(ENT[0])[:600]); print(collections.Counter(len(e) if hasattr(e, '__len__') else 0 for e in ENT).most_common(10))
import inspect
for fn in ('pour_items', 'row_of', 'readback'): 
    try: print(fn, globals()[fn].__code__.co_varnames[:14])
    except Exception as x: print(fn, x)
