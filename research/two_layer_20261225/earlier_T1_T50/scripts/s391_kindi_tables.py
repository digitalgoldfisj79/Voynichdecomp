"""T49: the pairing count on every table of al-Kindi, De gradibus (Wuerzburg Arabic and Latin Corpus, from McVaugh's edition), read row by row.  Usage: python3 -I s391_kindi_tables.py"""
import os, re, json, random, numpy as np
os.chdir('/home/claude'); rnd = random.Random(20261223); s = open('ext_kindi/Kindi_Grad_la.xml', encoding='utf8').read()
def roman(n):
    out = ''
    for v, r in ((1000, 'm'), (500, 'd'), (100, 'c'), (50, 'l'), (10, 'x'), (5, 'v'), (1, 'i')):   # additive, as the scribe writes (iiii, viiii)
        while n >= v: out += r; n -= v
    return out
TAB = []
for t in re.findall(r'<table>.*?</table>', s, flags=re.S):
    rows = []
    for r in re.findall(r'<row>(.*?)</row>', t, flags=re.S): rows.append([re.sub(r'<[^>]+>', '', c).replace('[', '').replace(']', '').replace('.', ' ').strip() for c in re.findall(r'<cell[^>]*?(?:/>|>(.*?)</cell>)', r, flags=re.S)])
    TAB.append(rows)
def clean(rows, header=True):
    out = []
    for r in rows[1:] if header else rows:
        if r and r[0] == '' and out and len(TAB) and any(r): out[-1] = [a + ' ' + b for a, b in zip(out[-1], r)]          # printed continuation line
        else: out.append(r)
    return out
wide = [a + b + c for a, b, c in zip(clean(TAB[11]), [r[1:] for r in clean(TAB[12])], clean(TAB[13]))]
MED = [clean(TAB[i]) for i in range(1, 11)] + [wide]; NUM = [clean(TAB[0], False), clean(TAB[14], False)]
def words(row, rom):
    w = [x for c in row for x in c.split()]
    w = ['3', x[1:]] if False else w
    out = []
    for x in w:
        if x == '31': out += ['3', '1']                                     # the edition's "31" = drachm sign and 1
        else: out.append(x)
    if rom: out = [roman(int(x)) if x.isdigit() and x != '3' else ('s' if x == '½' else x) for x in out]
    return [x for x in out if x]
lag1 = lambda x: float(np.corrcoef(np.asarray(x[:-1], float), np.asarray(x[1:], float))[0, 1]); out = {}
for name, tabs in (('medicine tables', MED), ('all tables', [NUM[0]] + MED + [NUM[1]])):
    for sp, rom in (("edition's spelling", False), ('figures as Roman numerals', True)):
        rows = [words(r, rom) for t in tabs for r in t]; rows = [r for r in rows if r]; L = [[len(w) for w in r] for r in rows]; flat = [x for r in L for x in r]; base = lag1(flat)
        full = [lag1(rnd.sample(flat, len(flat))) for _ in range(2000)]; ins = [lag1([x for r in L for x in rnd.sample(r, len(r))]) for _ in range(500)]
        big = [r for r in L if len(r) >= 2]; lm = float(np.std([np.mean(r) for r in big])); ex = [float(np.std([np.mean(rnd.sample(flat, len(r))) for r in big])) for _ in range(500)]
        o = out[f'{name}, {sp}'] = dict(tables=len(tabs), rows=len(rows), words=len(flat), mean_length=float(np.mean(flat)), as_written=base, full_shuffle_sd=float(np.std(full, ddof=1)), z=(base - float(np.mean(full))) / float(np.std(full, ddof=1)), inside_row_shuffle=float(np.mean(ins)), inside_row_sd=float(np.std(ins, ddof=1)), sd_ratio=lm / float(np.mean(ex)), sd_ratio_null_sd=float(np.std(ex, ddof=1) / np.mean(ex)), first_word_mean=float(np.mean([r[0] for r in L])), other_words_mean=float(np.mean([x for r in L for x in r[1:]])), sample=[' '.join(r) for r in rows[:6]])
        print(f"{name}, {sp:26s} tables {o['tables']:2d} rows {o['rows']:3d} words {o['words']:3d} | as written {o['as_written']:+.3f} (shuffle SD {o['full_shuffle_sd']:.3f}, z {o['z']:+.1f}) | inside-row shuffle {o['inside_row_shuffle']:+.3f} (SD {o['inside_row_sd']:.3f}) | row means SD/random {o['sd_ratio']:.2f} (random spread {o['sd_ratio_null_sd']:.2f}) | first word {o['first_word_mean']:.1f} against {o['other_words_mean']:.1f}")
json.dump(out, open('work/T49/kindi_tables.json', 'w'), indent=1, ensure_ascii=False); print(out['medicine tables, figures as Roman numerals']['sample'])
