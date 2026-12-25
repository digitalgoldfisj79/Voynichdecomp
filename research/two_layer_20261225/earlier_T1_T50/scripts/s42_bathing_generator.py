"""T4 matched control: same-line and neighbouring-line record statistics on generator streams tuned to the bathing pages.
Usage: python3 -I s42_bathing_generator.py OUTJSONL"""
import sys, json
OUT = sys.argv[1]
src = open('scripts/s40_record_adjacent.py').read().split("if __name__ == '__main__':")[0]
ns = {'__name__': 'A'}; sys.argv = [sys.argv[0], '/dev/null']; exec(compile(src, 's40_head', 'exec'), ns); measure_pairs = ns['measure_pairs']
cal = json.load(open('work/timm_bathing/bathing_calibration.json')); rows = cal['rows']
with open(OUT, 'w') as fh:
    for s in range(1, 7):
        lines = [l.split() for l in open(f'work/timm_bathing/bathing_selfcite_seed{s}.txt') if l.split()]; pages, cur, last, bad = [], [], None, 0
        for Ln, (pg, n) in zip(lines, rows):
            if len(Ln) != n: bad += 1
            if pg != last and cur: pages.append(cur); cur = []
            cur.append(Ln); last = pg
        if cur: pages.append(cur)
        for mode in ('same', 'neighbour'):
            r = measure_pairs(pages, 'same' if mode == 'same' else 'adj', seed=20264400 + s); r.update(name=f'generator bathing-tuned s{s}', mode=mode, misaligned=bad, pages=len(pages)); fh.write(json.dumps(r) + '\n'); fh.flush()
            print(f"generator bathing-tuned s{s} {mode:9s} pages {len(pages)} misaligned {bad} tok {r['tokens']} pairs {r['pairs']:6d} | Q all {r['real'][0]:.0f}/{r['mean'][0]:.0f} z{r['z'][0]:+5.1f} | X2 all z{r['z'][1]:+5.1f} | Q unrelated z{r['z'][2]:+5.1f} | X2 unrelated z{r['z'][3]:+5.1f} | max z{r['maxz']:+5.1f} fw p {r['fw_p']:.4f}", flush=True)
