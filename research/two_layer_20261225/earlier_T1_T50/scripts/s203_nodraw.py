"""T33 correction: 'plain spaces' in s76_mymarks.pkl and T14_key.pkl include breaks at ZL's drawing marks <->.  Builds copies without them and reruns last night's scripts on the copies (old files untouched; results go to work/nodraw_*).
Usage: python3 s203_nodraw.py build | run <script> [args]"""
import sys, os, builtins, collections, pickle; os.chdir('/home/claude'); sys.path.insert(0, '/home/claude/scripts')
if sys.argv[1] == 'build':
    av = sys.argv; sys.argv = ['x', 'none']; exec(compile(open('/home/claude/scripts/s199_wide_real.py').read().rsplit("if __name__ ==", 1)[0], 's199', 'exec'), globals()); sys.argv = av
    R = pickle.load(open('work/s76_breaks.pkl', 'rb'))['rows']; MK = pickle.load(open('work/s76_mymarks.pkl', 'rb')); P = [r for r in R if 'P' in r['u']]; nb = collections.Counter((r['f'], r['ln']) for r in P); allr = collections.Counter((r['f'], r['ln']) for r in R); FILES['ZLF'] = 'ext2/voynich-units/data/voynich-units/ZL3b.txt'; T = text({r['f'] for r in P}, 'ZLF'); N = dict(MK); at = set(); C = collections.defaultdict(collections.Counter)
    for r in P:
        k = (r['f'], r['ln'], r['i']); g = f"hand {r['H']}, {r['Lang']}, {r['Ill']}"; t = T.get((r['f'], str(r['ln']))); inside = r['kind'] == 0 and MK.get(k) == 1 and 0 < r['i'] < nb[k[:2]] - 1
        if not inside: continue
        C[g]['plain'] += 1
        if t is None or sum(map(len, t['S'])) != nb[k[:2]] + 1: C[g]['not matched'] += 1; continue
        cuts = np.cumsum([len(s) for s in t['S']])[:-1] - 1
        if r['i'] in cuts: at.add(k); N[k] = 3; C[g]['at a drawing'] += 1
    pickle.dump(N, open('work/T33_marks_nodraw.pkl', 'wb')); K = pickle.load(open('work/T14_key.pkl', 'rb')); it = K.items() if isinstance(K, dict) else enumerate(K); k0 = next(iter(it)); print('ink key row:', k0); n = m = 0; K2 = {}
    for i, k in (K.items() if isinstance(K, dict) else enumerate(K)):
        k = dict(k); n += k['mark'] == 1; key = (k['f'], int(k['line']), int(k['i']) - 1)
        if key in at: k['mark'] = 3; m += 1
        K2[i] = k
    pickle.dump(K2, open('work/T33_inkkey_nodraw.pkl', 'wb')); print(f'ink key: {n} plain, {m} of them at a drawing'); [print(f'   {g:18s} plain inside the line {c["plain"]:5d} | at a drawing mark {c["at a drawing"]:4d} ({c["at a drawing"] / c["plain"]:.1%}) | not matched {c["not matched"]}') for g, c in sorted(C.items(), key=lambda x: -x[1]['plain'])]
else:
    _o = builtins.open; SW = {'work/s76_mymarks.pkl': 'work/T33_marks_nodraw.pkl', 'work/T14_key.pkl': 'work/T33_inkkey_nodraw.pkl'}
    def open2(p, mode='r', *a, **k):
        if p in SW: p = SW[p]
        elif 'w' in mode and isinstance(p, str) and p.startswith('work/'): p = 'work/nodraw_' + p[5:]
        return _o(p, mode, *a, **k)
    builtins.open = open2; path = '/home/claude/scripts/' + sys.argv[2]; sys.argv = [path] + sys.argv[3:]; exec(compile(_o(path).read(), path, 'exec'), {'__name__': '__main__', '__file__': path})
