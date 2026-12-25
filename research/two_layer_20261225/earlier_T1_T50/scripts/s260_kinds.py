"""T35 extension, look back (post hoc, said so): which of the unused spaces carry the drop?  Strength of the link and chance of a dip by kind of space; then the slope with a strength of its own for every kind."""
import sys; sys.argv = ['x', 'none']; exec(compile(open('/home/claude/scripts/s259_extend.py').read().rsplit("if __name__ ==", 1)[0], 's259', 'exec'), globals())
CH = pickle.load(open('work/T35/chance.pkl', 'rb')); Z = Ext(); K = pickle.load(open('work/T33_inkkey_nodraw.pkl', 'rb')); mk = np.array([K[x['id']]['mark'] for x in Z.X]); i = np.array([x['i'] for x in Z.X]); n = np.array([x['n'] for x in Z.X]); inner = (i > 1) & (i < n); kinds = {'inner, plain, used before': Z.old, 'inner, plain, no width': inner & (mk == 1) & ~Z.old, 'inner, doubtful': inner & (mk == 2), 'inner, unmatched': inner & (mk == 0), 'first of the line': i == 1, 'last of the line': (i == n) & (i > 1)}; OUT = {}
def fitk(lagS, off, real, P, q, mask, D):
    """slope with own strengths for the kinds in D (columns)"""
    w = P[mask].mean(0); Pc = P - w; q = q - q[mask].mean(); BB, TT, OO, SS = [], [], [], []
    for (p, ix), L, o, s_ in zip(Z.B, lagS, off, real):
        r = np.where(mask[ix])[0]
        if len(r) == 0: continue
        S = L.sum(2); T_ = np.concatenate([S[:, :, None] * D[ix][:, None, :], (L * Pc[ix][:, None, :]).sum(2)[:, :, None], (L[:, :, 0] * Z.e[ix][:, None])[:, :, None], q[ix][:, None, None] * Z.own[ix][None, :, :]], 2)[r]; BB.append((p, r)); TT.append(T_); OO.append(o[r]); SS.append(np.asarray(s_)[r])
    k = D.shape[1]; b, se = cl(BB, TT, OO, np.r_[np.full(k, .01), 1e-6, 1., np.full(Z.own.shape[1], 1.)], SS, np.r_[np.ones(k), np.zeros(2 + Z.own.shape[1])]); return b, se
Q = between6(Z.X, CH['T34']); P = Pof(Q); print('kind of space                     n   mean chance of a dip   strength of the link C (SE)   slope inside this kind (SE)')
for link in ('C', 'ALL'):
    lagS, off, w, real = setup(Z, LINKS[link], None); print(link)
    for nm, m in kinds.items(): b, se = fitk(lagS, off, real, P, Q[:, 0], m, np.ones((len(Z.X), 1))); OUT[f'{link} | {nm}'] = [int(m.sum()), float(Q[m, 0].mean()), float(b[0]), float(se[0]), float(b[1]), float(se[1])]; print(f'   {nm:28s} {m.sum():6d}   {Q[m, 0].mean():.3f}   {b[0]:.2f} ({se[0]:.2f})   {b[1]:+.2f} ({se[1]:.2f})')
    D = np.stack([m for m in kinds.values()], 1).astype(float); keep = D.sum(0) > 0; D = D[:, keep]; al = np.ones(len(Z.X), bool)
    for nm, m in (('all together, a strength for each kind', al), ('new spaces, a strength for each kind', ~Z.old)): b, se = fitk(lagS, off, real, P, Q[:, 0], m, D); k = D.shape[1]; OUT[f'{link} | {nm}'] = [float(b[k]), float(se[k])]; print(f'   {nm:44s} slope {b[k]:+.2f} (SE {se[k]:.2f})')
json.dump(OUT, open('work/T35/kinds.json', 'w'), indent=1)
