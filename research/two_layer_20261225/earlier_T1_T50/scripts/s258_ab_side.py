"""T35 (A) and (B) again: the link of the opening to the last glyph before, at the dips, with every reading of the ink.   Usage: python3 s258_ab_side.py"""
import sys; exec(compile(open('/home/claude/scripts/s230_q_or_all.py').read().rsplit("if __name__ ==", 1)[0], 's230', 'exec'), globals())
if __name__ == '__main__':
    X = load4(); CH = pickle.load(open('work/T35/chance.pkl', 'rb')); f = np.array([x['R'][0] for x in X], dtype=object); fo = np.where(f == 'q', 'o', f); oq = np.array([x['R'][0] == 'o' or x['R'][:2] == ['q', 'o'] for x in X]); OUT = {}; rg = np.random.default_rng(3580); pg = np.array([x['pg'] for x in X], dtype=object); cell = thirds(np.array([x['e'] for x in X])); by = collections.defaultdict(list); [by[(p, c)].append(i) for i, (p, c) in enumerate(zip(pg, cell))]; by = [np.array(v) for v in by.values()]
    for nm in ('T34', 'new', 'T34 all labels', 'new all labels', 'away'):
        pd = np.array([CH[nm].get(x['id'], np.nan) for x in X]); h = np.isfinite(pd); print(f'{nm} ({h.sum()} spaces, mean chance {pd[h].mean():.2f}, spread {pd[h].std():.3f})')
        for tag, g, m in (('all openings', f, h), ('(A) only the choice between qo- and o-', f, h & oq), ('(B) openings other than qo- and o-', f, h & (f != 'q') & (f != 'o')), ('(B2) qo- and o- counted as one', fo, h)):
            XX = [x for x, z in zip(X, m) if z]; b, se = runf(XX, pd[m], g[m]); OUT[f'{nm} | {tag}'] = [b.tolist(), se.tolist(), int(m.sum())]; print(f'   {tag:42s} n {m.sum():5d} strength {b[0]:.2f}, lost at a dip {b[1]:+.2f} (SE {se[1]:.2f}; {b[1] / se[1]:+.1f} SE)', flush=True)
    for tag, g, m in (('all openings', f, np.ones(len(X), bool)), ('(A) only the choice between qo- and o-', f, oq), ('(B) openings other than qo- and o-', f, (f != 'q') & (f != 'o'))):
        pd = np.array([CH['new'].get(x['id'], np.nan) for x in X]); pd = np.where(np.isfinite(pd), pd, np.nanmean(pd)); V = []
        for _ in range(20): q = pd.copy(); [q.__setitem__(v, pd[v][rg.permutation(len(v))]) for v in by]; V.append(runf([x for x, z in zip(X, m) if z], q[m], g[m])[0][1])
        OUT[f'new, dealt | {tag}'] = [float(np.mean(V)), float(np.std(V))]; print(f'   new reading dealt at random, {tag}: {np.mean(V):+.2f} (SD {np.std(V):.2f})')
    json.dump(OUT, open('work/T35/ab_side.json', 'w'), indent=1)
