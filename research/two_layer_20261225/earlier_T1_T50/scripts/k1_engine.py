"""K1 contracted-word cipher: Latin word -> [et-prefix y][onset][gallows][e-run][ending], plus a function-word nomenclator.
All mappings live in the five CSVs in KEYDIR so the key can be tweaked without touching code.
Usage:
  python3 -I k1_engine.py KEYDIR encrypt "latin text ..."
  python3 -I k1_engine.py KEYDIR decrypt "voynich words ..."  LATIN_VOCAB.pkl
  python3 -I k1_engine.py KEYDIR fitcard LATIN_EXPANDED.pkl SLIM.json
"""
import csv, sys, re, json, pickle, collections, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from latin_norm import norm
VOW = set('aeiou')

def load(keydir):
    rd = lambda f: list(csv.DictReader(open(os.path.join(keydir, f), encoding='utf-8')))
    K = {}
    K['nom'] = {r['latin']: r['code'] for r in rd('key_nomenclator.csv')}
    K['onset'] = [(r['latin'], r['code']) for r in rd('key_onset.csv')]
    K['gal'] = sorted([(r['latin'], r['code']) for r in rd('key_gallows.csv')], key=lambda x: -len(x[0]))
    K['ev'] = {r['latin']: r['code'] for r in rd('key_evowel.csv')}
    K['end'] = sorted([(r['latin'], r['code']) for r in rd('key_ending.csv')], key=lambda x: -len(x[0]))
    return K

def enc_word(w, K):
    """Return (code, parts) for one normalised Latin word."""
    if w in K['nom'] and not K['nom'][w].endswith('+'):
        return K['nom'][w], ('nom',)
    # ending
    end_l, end_c = '', 'y'
    for l, c in K['end']:
        if w.endswith(l) and len(w) > len(l): end_l, end_c = l, c; break
    if not end_l and w and w[-1] in VOW: end_l, end_c = w[-1], dict(K['end']).get(w[-1], 'y')
    body = w[:len(w) - len(end_l)] if end_l else w
    # onset
    on_c, rest, gallows_onset = '', body, False
    for l, c in K['onset']:
        if l == 'VOWEL': continue
        if body.startswith(l) and (l not in ('v',) or (len(body) > 1 and body[1] in VOW)):
            on_c, rest = c, body[len(l):]; break
    if not on_c:
        if body[:1] in VOW or body[:1] == 'v':
            on_c, rest = dict(K['onset'])['VOWEL'], body[1:]
        else:
            on_c, rest = body[:1], body[1:]
    gallows_onset = on_c in ('k', 't', 'p', 'f', 'cph', 'cth', 'ckh', 'cfh') or on_c.startswith('q')
    # gallows from first consonant cluster of the remaining stem
    g_c = ''
    if not gallows_onset:
        m = re.search(r'[^aeiou]+', rest)
        if m:
            cl = m.group(0)
            for l, c in K['gal']:
                if cl.startswith(l): g_c = c; break
    # e-run from the first vowel of the remaining stem (or the onset vowel)
    m = re.search(r'[aeiou]', rest)
    ev = K['ev'].get(m.group(0), '') if m else ''
    code = on_c + g_c + ev + end_c
    code = re.sub(r'e{4,}', 'eee', code)
    return code, (on_c, g_c, ev, end_c)

def encrypt(words, K):
    out = []; i = 0
    ws = [w for w in words if w]
    while i < len(ws):
        w = ws[i]
        if K['nom'].get(w, '').endswith('+'):        # fused prefix (et -> y + next word)
            pre = K['nom'][w][:-1]
            if i + 1 < len(ws) and not K['nom'].get(ws[i+1], '').endswith('+'):
                c, _ = enc_word(ws[i+1], K); out.append(pre + c); i += 2; continue
            out.append(pre); i += 1; continue
        c, _ = enc_word(w, K); out.append(c); i += 1
    return out

def build_index(vocab_counts, K):
    idx = collections.defaultdict(collections.Counter)
    for w, n in vocab_counts.items():
        c, _ = enc_word(w, K); idx[c][w] += n
    for l, c in K['nom'].items():
        if not c.endswith('+'): idx[c][l] += vocab_counts.get(l, 1) * 10   # nomenclator wins
    return idx

def decrypt(vwords, K, idx):
    pre = next((c[:-1] for l, c in K['nom'].items() if c.endswith('+')), None)
    res = []
    for v in vwords:
        cands = []
        if v in idx: cands += [(w, n, '') for w, n in idx[v].most_common(4)]
        if pre and v.startswith(pre) and v[len(pre):] in idx:
            cands += [('et ' + w, n, 'fused') for w, n in idx[v[len(pre):]].most_common(3)]
        if pre and v == pre: cands.append(('et', 999, ''))
        cands.sort(key=lambda x: -x[1])
        res.append((v, cands))
    return res

def vms_herbal(slim):
    d = json.load(open(slim)); fnum = lambda f: int(re.match(r'f(\d+)', f).group(1))
    herb = lambda f: (1 <= fnum(f) <= 57 and f != 'f57v') or fnum(f) in (65, 66)
    W = []; lines = {}
    for fol, L in d['pages'].items():
        for ln, rec in L.items():
            t = rec.get('t', {}).get('ZLZB')
            if not t: continue
            ws = [w for w in re.split(r'[ .]+', t) if w and re.fullmatch(r'[a-z]+', w)]
            lines[(fol, ln)] = ws
            if herb(fol): W += ws
    return W, lines

def card(ws):
    N = len(ws); C = collections.Counter(ws)
    fam = lambda w: ('n' if re.search(r'i*n$', w) else 'y' if w.endswith('y') else 'l' if w.endswith('l') else 'r' if w.endswith('r') else 'other')
    F = collections.Counter(fam(w) for w in ws)
    rep = sum(1 for a, b in zip(ws, ws[1:]) if a == b) / max(1, N - 1)
    return {'tokens': N, 'types': len(C), 'TTR': len(C) / N, 'mean_len_chars': sum(map(len, ws)) / N,
            'top10_share': sum(n for _, n in C.most_common(10)) / N, 'q_initial': sum(w.startswith('q') for w in ws) / N,
            'y_final': F['y'] / N, 'n_final': F['n'] / N, 'l_final': F['l'] / N, 'r_final': F['r'] / N,
            'adjacent_repeat': rep, 'hapax_share_types': sum(1 for n in C.values() if n == 1) / len(C),
            'top10': C.most_common(10)}

if __name__ == '__main__':
    keydir, mode = sys.argv[1], sys.argv[2]; K = load(keydir)
    if mode == 'encrypt':
        lw = [norm(w) for w in re.split(r'[\s·,.;:/]+', sys.argv[3])]
        print(' '.join(encrypt(lw, K)))
    elif mode == 'decrypt':
        vocab = collections.Counter(pickle.load(open(sys.argv[4], 'rb')))
        idx = build_index(vocab, K)
        for v, c in decrypt(sys.argv[3].split(), K, idx):
            print(f"{v:12s} -> " + (', '.join(f"{w}({n})" for w, n, _ in c) if c else '—'))
    elif mode == 'fitcard':
        lat = pickle.load(open(sys.argv[3], 'rb'))
        VW, _ = vms_herbal(sys.argv[4])
        ct = encrypt(lat, K)[:len(VW)]
        A, B = card(ct), card(VW)
        for k in A:
            if k == 'top10': continue
            print(f"{k:20s} K1(Latin) {A[k]:10.4f}   Voynich herbal {B[k]:10.4f}")
        print('K1 top10:', A['top10']); print('VMS top10:', B['top10'])
