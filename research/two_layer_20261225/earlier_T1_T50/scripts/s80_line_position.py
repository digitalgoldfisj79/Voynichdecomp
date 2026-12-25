"""T13 uncertainty check: is the narrow gap before a- a line-end squeeze?  Frozen compare() of s77_widths.py, first break and last two breaks of each line left out.
Also median width of plain breaks by place counted from the line end.  Usage: python3 -I s80_line_position.py OUTJSON"""
import sys, json, collections
import numpy as np
OUT = sys.argv[1]; src = open('scripts/s77_widths.py').read().split("\nif MODE == 'phase1':")[0].replace("MODE, OUT = sys.argv[1], sys.argv[2]", "MODE = 'check'")
exec(src)
nb = collections.Counter((r['f'], r['ln']) for r in rows)
for r in rows: r['from_end'] = nb[(r['f'], r['ln'])] - r['i']          # 1 = last break of the line
res = {}; MAIN = 'B, hands 2 and 3'
for cell in (MAIN, 'A, hand 1'):
    S = [r for r in ok if CELL[cell](r)]; mid = [r for r in S if r['i'] >= 1 and r['from_end'] >= 3]; res[cell] = {'breaks_kept': len(mid), 'of': len(S)}
    for nm, lg, fg, comp in (('a after -r against o after -r', 'r', 'a', 'o'), ('a after -s against o after -s', 's', 'a', 'o')):
        c = [r for r in mid if r['lg'] == lg and r['fg'] == fg]; m = [r for r in mid if r['lg'] == lg and r['fg'] == comp]
        if len(c) < 20 or len(m) < 20: continue
        res[cell][nm + ' (line middles only)'] = compare(c, m, 12); show(f'{cell} | {nm} (line middles only)', res[cell][nm + ' (line middles only)'])
    pl = [r for r in S if r['zmark'] == 1]; res[cell]['plain breaks, median width by place from the line end'] = {}
    for k, lab in ((1, 'last break'), (2, 'second from the end'), (3, 'third from the end')):
        v = [r['v'] for r in pl if r['from_end'] == k]; res[cell]['plain breaks, median width by place from the line end'][lab] = dict(n=len(v), median=round(float(np.median(v)), 2))
    v = [r['v'] for r in pl if r['from_end'] >= 4]; res[cell]['plain breaks, median width by place from the line end']['fourth from the end or earlier'] = dict(n=len(v), median=round(float(np.median(v)), 2))
    v = [r['v'] for r in pl if r['i'] == 0]; res[cell]['plain breaks, median width by place from the line end']['first break of the line'] = dict(n=len(v), median=round(float(np.median(v)), 2))
    print(' ', cell, res[cell]['plain breaks, median width by place from the line end'])
    a = [r for r in S if r['lg'] == 'r' and r['fg'] == 'a']; o = [r for r in S if r['lg'] == 'r' and r['fg'] == 'o']
    res[cell]['share in the last two breaks of a line'] = {'a after -r': round(float(np.mean([r['from_end'] <= 2 for r in a])), 3), 'o after -r': round(float(np.mean([r['from_end'] <= 2 for r in o])), 3)}; print('  share in the last two breaks:', res[cell]['share in the last two breaks of a line'])
json.dump(res, open(OUT, 'w'), indent=1)
