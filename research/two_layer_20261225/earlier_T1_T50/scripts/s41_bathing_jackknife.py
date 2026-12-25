"""T4 robustness of the bathing line signal: leave one page out, and first half against second half of the section.
Same-line pairs, full vord, Q and X2, frozen strata; 150 + 400 draws each.   Usage: python3 -I s41_bathing_jackknife.py OUTJSONL"""
import sys, json
OUT = sys.argv[1]
src = open('scripts/s40_record_adjacent.py').read().split("if __name__ == '__main__':")[0]
ns = {'__name__': 'A'}; sys.argv = [sys.argv[0], '/dev/null']; exec(compile(src, 's40_head', 'exec'), ns); L, measure_pairs = ns['L'], ns['measure_pairs']
P = L.vms_pages(L.sections()['bathing']); folios = [f for f in L.slim()['pages'] if L.sections()['bathing'](f) and any((r.get('t') or {}).get('ZLZB') for r in L.slim()['pages'][f].values())]
with open(OUT, 'w') as fh:
    jobs = [(f'without {folios[i]}', P[:i] + P[i + 1:]) for i in range(len(P))] + [('first half of the section', P[:len(P) // 2]), ('second half of the section', P[len(P) // 2:])]
    for i, (name, pages) in enumerate(jobs):
        r = measure_pairs(pages, 'same', ndraw=400, seed=20264300 + i); r['name'] = name; fh.write(json.dumps(r) + '\n'); fh.flush()
        print(f"{name:28s} tok {r['tokens']:5d} | Q all z{r['z'][0]:+5.1f} | Q unrelated z{r['z'][2]:+5.1f} | X2 all z{r['z'][1]:+5.1f} | fw p {r['fw_p']:.4f}", flush=True)
