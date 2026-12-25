"""T16-c descriptive: is the bench against q/o/d difference in the gap after a vord a uniform shift or a minority of tight breaks?  Usage: python3 -I s108_shift_or_mixture.py OUTJSON"""
import sys
OUTD = sys.argv[1]; s7 = open('scripts/s107_first_glyph_bounds.py').read(); sys.argv = ['x', '/dev/null']; exec(s7.split("# ---------- C1")[0].replace("OUTC = sys.argv[1]; ", "")); exec(s7.split("# ---------- C2 / C3")[1].split("c2 = {}; H2")[0])
res = {}; rng = np.random.default_rng(808); A = Reg(ALL); r = A.y0 - A.U @ (A.U.T @ A.y0); be = A.Zraw[:, 0] == 1; qo = A.Zraw[:, 1] == 1; QS = (.10, .25, .50, .75, .90); qd = lambda idx: np.array([np.quantile(r[idx & be], q) - np.quantile(r[idx & qo], q) for q in QS])
ob = qd(np.ones(len(r), bool)); pages = sorted({x['f'] for x in ALL}); pix = {f: np.array([j for j, x in enumerate(ALL) if x['f'] == f]) for f in pages}; bs = []
for _ in range(300):
    ix = np.concatenate([pix[f] for f in rng.choice(pages, len(pages))]); rr, b_, q_ = r[ix], be[ix], qo[ix]; bs.append([np.quantile(rr[b_], q) - np.quantile(rr[q_], q) for q in QS])
se = np.array(bs).std(0); res['quantiles of the layout residual: bench minus q/o/d'] = {f'{int(q * 100)}th': [round(float(o), 3), round(float(s), 3)] for q, o, s in zip(QS, ob, se)}; print('quantile differences (value, SE):', res['quantiles of the layout residual: bench minus q/o/d'])
raw = np.array([x['raw'] for x in ALL]); tight = (raw < np.array([P10[x['H']] for x in ALL])).astype(float); doubt = np.array([float(x['mark'] == 2) for x in ALL]); oth = ~(be | qo)
sh = lambda v: {g: round(float(v[m].mean()), 4) for g, m in (('bench', be), ('q/o/d', qo), ('other', oth))}
res['tight breaks'] = dict(shares=sh(tight), regression=A.run(tight), within_lines=Reg(ALL, line_fe=True).run(tight)); print('tight', res['tight breaks'])
res['doubtful marks'] = dict(shares=sh(doubt), regression=A.run(doubt), within_lines=Reg(ALL, line_fe=True).run(doubt)); print('doubtful', res['doubtful marks'])
res['raw gap medians'] = {g: round(float(np.median(raw[m])), 3) for g, m in (('bench', be), ('q/o/d', qo), ('other', oth))}; res['letter width in pixels (median over pages)'] = round(float(np.median([PG[f]['cw'] for f in pages])), 1); print(res['raw gap medians'], res['letter width in pixels (median over pages)'])
json.dump(res, open(OUTD, 'w'), indent=1)
