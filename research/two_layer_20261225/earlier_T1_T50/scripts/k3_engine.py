"""K3(n): K2 + stem consonant clusters beyond the gallows slot encoded through key_medial.csv, stem vowels through key_vowel.csv.
n = config['n_medial'] (max medial clusters). Frozen by sha256 (RESULTS_running.md)."""
import sys, os, re, json, csv, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import k1_engine as E1, k2_engine as E2
GALLOWS_CODES = ('k', 't', 'p', 'f', 'cph', 'cth', 'ckh', 'cfh')
STOPS = set('ckqgxtdpbfv')
def load(keydir):
    K = E2.load(keydir)
    rd = lambda f: list(csv.DictReader(open(os.path.join(keydir, f), encoding='utf-8')))
    K['med'] = {r['latin']: r['code'] for r in rd('key_medial.csv')}
    K['vow'] = {r['latin']: r['code'] for r in rd('key_vowel.csv')}
    return K
def enc_word(w, K):
    if w in K['nom'] and not K['nom'][w].endswith('+'): return K['nom'][w], ('nom',)
    end_l, end_c = '', 'y'
    for l, c in K['end']:
        if w.endswith(l) and len(w) > len(l): end_l, end_c = l, c; break
    body = w[:len(w) - len(end_l)] if end_l else w
    on_c, rest = '', body
    for l, c in K['onset']:
        if l == 'VOWEL': continue
        if body.startswith(l) and (l != 'v' or (len(body) > 1 and body[1] in 'aeiou')):
            on_c, rest = c, body[len(l):]; break
    if not on_c:
        if body[:1] in 'aeiou' or body[:1] == 'v': on_c, rest = dict(K['onset'])['VOWEL'], body[1:]
        else: on_c, rest = body[:1], body[1:]
    gal_used = on_c in GALLOWS_CODES or on_c.startswith('q')
    groups = re.findall(r'[aeiou]+|[^aeiou]+', rest)
    g_c, tail, nmed = '', '', 0
    for grp in groups:
        if grp[0] in 'aeiou':
            tail += K['vow'].get(grp[0], '')
            continue
        if not gal_used and not g_c and grp[0] in STOPS:
            for l, c in K['gal']:
                if grp.startswith(l): g_c = c; break
            continue
        if nmed < K['cfg'].get('n_medial', 1):
            tail += K['med'].get(grp[0], ''); nmed += 1
    pre = on_c + g_c + tail
    if end_c in K['cfg']['legal_finals'] and pre and pre[-1] not in 'aoeiy':
        end_c = K['cfg']['legal_vowel'] + end_c
    code = re.sub(r'e{4,}', 'eee', pre + end_c)
    return code, (on_c, g_c, tail, end_c)
def encrypt(words, K):
    out = []; i = 0; ws = [w for w in words if w]
    while i < len(ws):
        w = ws[i]
        if K['nom'].get(w, '').endswith('+'):
            pre = K['nom'][w][:-1]
            if i + 1 < len(ws) and not K['nom'].get(ws[i+1], '').endswith('+'):
                c, _ = enc_word(ws[i+1], K); out.append(pre + c); i += 2; continue
            out.append(pre); i += 1; continue
        c, _ = enc_word(w, K); out.append(c); i += 1
    if K['cfg'].get('dy_merge'):
        nom_codes = set(K['nom'].values())
        for j in range(len(out) - 1):
            c = out[j]
            if c.endswith('y') and not c.endswith('dy') and c not in nom_codes and len(c) > 1 and out[j+1][:1] in K['cfg']['d_insert_before']:
                out[j] = c[:-1] + 'dy'
    return out
def build_index(vocab_counts, K):
    idx = collections.defaultdict(collections.Counter)
    for w, n in vocab_counts.items():
        c, _ = enc_word(w, K); idx[c][w] += n
    for l, c in K['nom'].items():
        if not c.endswith('+'): idx[c][l] += vocab_counts.get(l, 1) * 10
    return idx
decrypt = E2.decrypt
lookup_forms = E2.lookup_forms
