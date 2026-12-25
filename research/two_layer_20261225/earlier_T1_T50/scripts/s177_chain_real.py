"""T30 on herbal A, then the same chains on the period verse and registers (descriptive).  Usage: python3 s177_chain_real.py herbal | verse"""
import sys; MODE2 = sys.argv[1]; sys.argv = ['x', 'none']; exec(compile(open('/home/claude/scripts/s176_chain.py').read().rsplit("if __name__ ==", 1)[0], 's176', 'exec'), globals())
from concurrent.futures import ProcessPoolExecutor
def herbal(layer):
    s = open('scripts/s147_row_test.py').read().split("rg = np.random.default_rng(20262600")[0]; ns = {'__name__': 'R'}; sys.argv = ['x', 'real']; exec(compile(s, 's147', 'exec'), ns); return [(pg, [ns['U'](w) for w in ws]) for pg, _, ws in ns['herbalA'](layer)]
def one(a): layer, k, reps = a; return layer, k, run(herbal(layer), 3000 + k, reps, kinds=(k,), show=False)
def vone(a):
    k, L = a; o = run([(p, [list(w) for w in l]) for p, l in L], 77, 40, kinds=(0, 1, 2), lead=lambda g: False, trail=lambda g: False, show=False); return k, o['real'], o['A']['S'], o['B']['S'], o['A']['mean'], o['A']['sd'], o['0']['mean']
if __name__ == '__main__':
    if MODE2 == 'herbal':
        with ProcessPoolExecutor(2) as ex: R = list(ex.map(one, [(l, k, 500) for l in ('ZLZB', 'TTLI') for k in range(5)]))
        OUT = {}
        for l, k, o in R: OUT.setdefault(l, dict(real=o['real'], lead=o['lead'], trail=o['trail']))['0ABCD'[k]] = o['0ABCD'[k]]
        json.dump(OUT, open('work/T30_real.json', 'w'), indent=1)
        for l in OUT:
            o = OUT[l]; print(f'\n{l}: real slope {o["real"]:+.4f}; bench-led by place ' + ' '.join(f'{p} {x:.1%}' for p, x in zip(PL, o['lead'])) + ' | d-led ' + ' '.join(f'{x:.1%}' for x in o['trail']) + f' | real fall 2nd to 5th {o["lead"][0] - o["lead"][3]:.1%}')
            for k, nm in zip('0ABCD', ('no memory', 'ONE RULE: last glyph', 'first and last glyph', 'whole last vord', 'last two vords')): c = o[k]; print(f'   {k} {nm:22s} slope {c["mean"]:+.4f} (SD {c["sd"]:.4f}; 95% {c["lo"]:+.4f} to {c["hi"]:+.4f})  S {c["S"]:.2f} | bench-led ' + ' '.join(f'{x:.1%}' for x in c['lead']) + ' | d-led ' + ' '.join(f'{x:.1%}' for x in c['trail']) + f' | fall {c["fall"][0]:.1%} (SD {c["fall"][1]:.1%})')
    else:
        T = pickle.load(open('work/T28_texts.pkl', 'rb'))['T']; J = []
        for o in json.load(open('work/T28_bounds.json')):
            if o['group'] in ('verse by the line', 'records'): b = T[o['text']]['blocks']; b = b if len(b) > 3 else [b[0][i:i + 36] for i in range(0, len(b[0]), 36)]; L = [(p, l) for p, bl in enumerate(b) for l in bl][:3500]; J.append((o['text'], L))
        with ProcessPoolExecutor(2) as ex: R = list(ex.map(vone, J))
        json.dump(R, open('work/T30_verse.json', 'w')); print('period texts, one unit a line: slope, and the share made by the join of last letter to next first letter (A), by first and last letter (B)'); [print(f'   {k[:34]:34s} slope {r:+.4f}  A {a:.2f}  B {b:.2f}') for k, r, a, b, *_ in sorted(R, key=lambda x: -x[2])]; import statistics as st; print('   median share A', round(st.median(x[2] for x in R), 2), 'B', round(st.median(x[3] for x in R), 2))
