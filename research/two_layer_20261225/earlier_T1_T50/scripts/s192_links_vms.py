"""T32 Stage A on the manuscript (no widths read).  Usage: python3 s192_links_vms.py"""
import sys; exec(compile(open('/home/claude/scripts/s191_links.py').read().rsplit("if __name__ ==", 1)[0], 's191', 'exec'), globals())
from concurrent.futures import ProcessPoolExecutor
def table():
    """all plain inside-the-line junctions of the manuscript with hand, language, kind of page (widths left out)"""
    MK = pickle.load(open('work/s76_mymarks.pkl', 'rb')); R = pickle.load(open('work/s76_breaks.pkl', 'rb'))['rows']; nl = collections.Counter((r['f'], r['ln']) for r in R)
    return [(r['f'], U(r['L']), U(r['R']), r['H'], r['Lang'], r['Ill']) for r in R if 'P' in r['u'] and r['kind'] == 0 and MK.get((r['f'], r['ln'], r['i'])) == 1 and 0 < r['i'] < nl[(r['f'], r['ln'])] - 1 and re.fullmatch('[a-z]+', r['L']) and re.fullmatch('[a-z]+', r['R'])]
def takahashi():
    av = sys.argv; sys.argv = ['x', 'none']; G = {}; exec(compile(open('scripts/s187_join_bounds.py').read().rsplit("if __name__ ==", 1)[0], 's187', 'exec'), G); sys.argv = av; return [(a[0], U(a[8]), U(a[9])) for a in G['junctions']('IT') if not a[6] and not a[7] and a[5] == '.']
def cut(P, n=2752, per=32): return [(k // per, a[1], a[2]) for k, a in enumerate(P[:n])]
if __name__ == '__main__':
    A, _ = herbal_pairs(); T = table(); B = [x for x in T if x[4] == 'B' and x[3] in ('2', '3')]; J = [('herbal A (ZL)', A), ('herbal A (Takahashi)', takahashi()), ('hand 1, all its pages', [x[:3] for x in T if x[3] == '1' and x[4] == 'A']), ('language B, bathing pages, same size', cut([x for x in B if x[5] == 'B'])), ('language B, star pages, same size', cut([x for x in B if x[5] == 'S'])), ('language B, hands 2 and 3, all', [x[:3] for x in B])]
    D = json.load(open('work/T32A_period.json')); G = {o['text']: o['group'] for o in json.load(open('work/T28_bounds.json'))}; prose = sorted(d['share'] for k, d in D.items() if G[k] == 'prose'); OUT = {}
    with ProcessPoolExecutor(2) as ex:
        for k, o, n, r in ex.map(one, J): s = share(o); OUT[k] = dict(o, n=n, share=s, ridges=r); print(f"{k:38s} n {n:5d} | touch {o['touch'][0]:+.4f} ({o['touch'][1]:.4f}) | left-far {o['left'][0]:+.4f} ({o['left'][1]:.4f}) | right-far {o['right'][0]:+.4f} ({o['right'][1]:.4f}) | both-far {o['both'][0]:+.4f} ({o['both'][1]:.4f}) | far together {o['far'][0]:+.4f} ({o['far'][1]:.4f}) | share at the touch {s:.0%}, above {np.mean([s > x for x in prose]):.0%} of {len(prose)} prose texts | ridges {r}", flush=True)
    json.dump(OUT, open('work/T32A_vms.json', 'w'), indent=1)
