"""T28 main run: the interior slope of every text, as written and rewrapped.
Groups follow the registration in out/RESULTS_running.md (set by genre, title and rhyme index before any slope was computed).
Usage: python3 s157_run_slopes.py   writes work/T28_slopes.json, work/T28_slopes.pkl, out/period_slope/T28_slopes.csv"""
import sys, os, json, pickle, csv, glob, math, time, zlib
sys.path.insert(0, '/home/claude/scripts'); os.chdir('/home/claude'); import s155_slope_lib as Q
from concurrent.futures import ProcessPoolExecutor
D = pickle.load(open('work/T28_texts.pkl', 'rb'))['T']; CL = pickle.load(open('work/T28_clauses.pkl', 'rb')); HA = pickle.load(open('work/T28_herbalA.pkl', 'rb'))
G = pickle.load(open('work/T28_ger_lines.pkl', 'rb')); period = lambda t: t.startswith('14') or t in ('15,1', '15,2')
RECORDS = {'ReF F002', 'ReF F281'}
def group(k, v):
    c = v['corpus']; r = v['rhyme']
    if c == 'Georgenberg': return 'verse by the line' if v['kind'] == 'verse' else 'prose'
    if c == 'Enikel': return 'verse by the line'
    if c == 'De Balneis' or c.startswith('Dutch'): return "verse by an edition's lines"
    if c == 'Nuremberg': return 'prose'
    if 'Druck' in (v.get('medium') or '') or not period(v['date']): return None
    if k in RECORDS: return 'records'
    if v['kind'] == 'verse':
        ref = G[k.split(' ', 1)[1]]['ref']
        if 'Edition' in ref or ref.startswith('['): return "verse by an edition's lines"
        if r >= 0.15: return 'verse by the line'
        if r <= 0.10: return 'verse written on'
        return None
    if v['kind'] == 'prose': return 'prose' if 'Edition' not in G[k.split(' ', 1)[1]]['ref'] else "prose by an edition's lines"
    if v['kind'] == 'charter': return 'charters'
    if v['kind'] == 'mixed': return 'prose'
    return None
JOBS = []
for k, v in D.items():
    if v.get('n5', 0) < 300: continue
    g = group(k, v)
    if g: JOBS.append((k, g, v['corpus'], v['date'], v['title'], [l for b in v['blocks'] for l in b]))
for k, v in CL.items():
    if v['usable'] >= 100: JOBS.append((k + ' | clauses', 'recipes cut one clause per line' if v['usable'] >= 300 and not v['date'].startswith(('12', '13')) else 'recipes cut one clause per line (small or 13th c.)', D[k]['corpus'] if k in D else 'Georgenberg', v['date'], v['title'], [l for l in v['lines'] if len(l) <= 16]))
CODE = {'first': lambda w: w[0], 'last': lambda w: w[-1], 'length': lambda w: min(len(w), 7)}
def one(job):
    k, g, c, d, t, L = job; o = dict(text=k, group=g, corpus=c, date=d, title=t, lines=len(L), n5=sum(len(l) >= 5 for l in L)); sd = zlib.crc32(k.encode())
    for nm, f in CODE.items():
        e = Q.encode(L, f); o[nm] = Q.slope(e, seed=sd + 1); o[nm + ' rewrapped'] = Q.rewrap(e, seed=sd + 2)
        for tag, a, b in (('5-7', 5, 7), ('8+', 8, 9999)):
            x = Q.slope(e, a, b, seed=sd + 3)
            if x['n'] >= 600: o[f'{nm} {tag}'] = x
    return o
if __name__ == '__main__':
    t0 = time.time(); print('texts to run', len(JOBS), flush=True)
    with ProcessPoolExecutor(2) as ex: R = list(ex.map(one, JOBS, chunksize=2))
    # herbal A (units already coded) and the approved generator tuned to the herbal pages
    def coded(lines, tag):
        o = {}
        for nm in ('first', 'last', 'length'):
            e = Q.encode(lines[nm], lambda x: x); o[nm] = Q.slope(e, seed=11); o[nm + ' rewrapped'] = Q.rewrap(e, seed=12)
            for t, a, b in (('5-7', 5, 7), ('8+', 8, 9999)): o[f'{nm} {t}'] = Q.slope(e, a, b, seed=13)
        o.update(text=tag, lines=len(lines['first']), n5=sum(len(l) >= 5 for l in lines['first'])); return o
    H = coded(HA, 'HERBAL A'); H['group'] = 'HERBAL A'; R.append(H)
    import re; U = re.compile(r'c[ktpf]h|ch|sh|[a-z]').findall
    for p in sorted(glob.glob('work/timm_herbal/herbal_selfcite_seed*.txt')):
        L = [l.split() for l in open(p).read().split('\n') if l.split()]; L = [[w for w in l if U(w)] for l in L]; o = coded(dict(first=[[U(w)[0] for w in l] for l in L], last=[[U(w)[-1] for w in l] for l in L], length=[[min(len(U(w)), 7) for w in l] for l in L]), os.path.basename(p)); o['group'] = 'self-citation generator'; R.append(o)
    json.dump(R, open('work/T28_slopes.json', 'w'), indent=1); pickle.dump(R, open('work/T28_slopes.pkl', 'wb')); print('done in', round(time.time() - t0), 's')
    w = csv.writer(open('out/period_slope/T28_slopes.csv', 'w', newline='')); w.writerow(['text', 'group', 'corpus', 'date', 'title', 'lines', 'lines of 5 or more'] + [f'{n} {x}' for n in ('first letter', 'last letter', 'word length') for x in ('slope in bits', 'chance spread', 'SDs', 'rewrapped mean', 'rewrapped spread', 'slope in lines of 5 to 7', 'slope in lines of 8 or more')])
    for o in R:
        row = [o['text'], o['group'], o.get('corpus', ''), o.get('date', ''), o.get('title', ''), o['lines'], o['n5']]
        for n in ('first', 'last', 'length'): row += [round(o[n]['effect'], 4), round(o[n]['null_sd'], 4), round(o[n]['z'], 1), round(o[n + ' rewrapped']['mean'], 4), round(o[n + ' rewrapped']['sd'], 4), round(o[f'{n} 5-7']['effect'], 4) if f'{n} 5-7' in o else '', round(o[f'{n} 8+']['effect'], 4) if f'{n} 8+' in o else '']
        w.writerow(row)
