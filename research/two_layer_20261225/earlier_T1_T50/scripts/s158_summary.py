"""T28 summary against the registered decision (H1-H8).  Usage: python3 s158_summary.py"""
import json, statistics as st, collections, numpy as np
R = json.load(open('/home/claude/work/T28_slopes.json')); by = collections.defaultdict(list)
for o in R: by[o['group']].append(o)
# Dutch: average the witnesses within a work, one row per work
def collapse(rows):
    out, dut = [], collections.defaultdict(list)
    for o in rows: (dut[o['corpus']].append(o) if o.get('corpus', '').startswith('Dutch') else out.append(o))
    for c, v in dut.items():
        m = dict(text=c, group=v[0]['group'], n5=sum(o['n5'] for o in v))
        for n in ('first', 'last', 'length'):
            m[n] = dict(effect=st.mean(o[n]['effect'] for o in v), null_sd=st.mean(o[n]['null_sd'] for o in v), z=st.median(o[n]['z'] for o in v)); m[n + ' rewrapped'] = dict(mean=st.mean(o[n + ' rewrapped']['mean'] for o in v), sd=st.mean(o[n + ' rewrapped']['sd'] for o in v))
            for t in ('5-7', '8+'):
                x = [o[f'{n} {t}']['effect'] for o in v if f'{n} {t}' in o]
                if x: m[f'{n} {t}'] = dict(effect=st.mean(x))
        out.append(m)
    return out
q = lambda x, p: float(np.quantile(x, p)); S = {}
order = ['HERBAL A', 'verse by the line', "verse by an edition's lines", 'records', 'recipes cut one clause per line', 'recipes cut one clause per line (small or 13th c.)', 'verse written on', 'prose', 'charters', 'self-citation generator']
for n in ('first', 'last', 'length'):
    print(f'\n== {n} ==   (bits; median [lowest, 5%, 95%, highest]; share at 3 SD; rewrapped median; lines of 5-7 and 8+ medians)')
    for g in order:
        rows = collapse(by[g])
        if not rows: continue
        e = [o[n]['effect'] for o in rows]; z = [o[n]['z'] for o in rows]; w = [o[n + ' rewrapped']['mean'] for o in rows]; a = [o[f'{n} 5-7']['effect'] for o in rows if f'{n} 5-7' in o]; b = [o[f'{n} 8+']['effect'] for o in rows if f'{n} 8+' in o]
        S[(g, n)] = dict(n=len(rows), median=st.median(e), lo=min(e), p5=q(e, .05), p95=q(e, .95), hi=max(e), share3=sum(x >= 3 for x in z) / len(z), rewrapped=st.median(w), short=st.median(a) if a else None, long=st.median(b) if b else None)
        s = S[(g, n)]; print(f"{g:52s} {s['n']:3d} | {s['median']:+.4f} [{s['lo']:+.4f}, {s['p5']:+.4f}, {s['p95']:+.4f}, {s['hi']:+.4f}] | 3 SD {s['share3']:.0%} | rewrapped {s['rewrapped']:+.4f} | " + (f"5-7 {s['short']:+.4f} " if a else '5-7   -    ') + (f"8+ {s['long']:+.4f}" if b else '8+ -'))
print('\nfirst-letter slope, text by text:')
for g in order:
    rows = sorted(collapse(by[g]), key=lambda o: -o['first']['effect'])
    if g == 'prose': print(f' {g}: top 12 and bottom 3'); rows = rows[:12] + rows[-3:]
    else: print(f' {g}:')
    for o in rows: print(f"   {o['text'][:44]:44s} {(o.get('title') or '')[:40]:40s} n5 {o['n5']:5d} first {o['first']['effect']:+.4f} ({o['first']['null_sd']:.4f}; {o['first']['z']:.1f}) rew {o['first rewrapped']['mean']:+.4f} ({o['first rewrapped']['sd']:.4f}) | last {o['last']['effect']:+.4f} ({o['last']['z']:.1f}) | length {o['length']['effect']:+.4f} ({o['length']['z']:.1f})")
json.dump({f'{g} | {n}': v for (g, n), v in S.items()}, open('/home/claude/work/T28_summary.json', 'w'), indent=1)
