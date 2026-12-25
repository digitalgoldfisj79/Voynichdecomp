"""K2 = K1 + (a) y/dy merged: d inserted before final y when the next word starts with o/q; -dy looked up as -y
(b) endings re-homed (no d) via key CSVs, (c) vowel o inserted before a bare final r/l/s/m/d after a non-vowel glyph.
Reads KEYDIR/config.json. Frozen by sha256 (see RESULTS_running.md)."""
import sys, os, re, json, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import k1_engine as E1
from latin_norm import norm
load_base = E1.load
def load(keydir):
    K = load_base(keydir); K['cfg'] = json.load(open(os.path.join(keydir, 'config.json')))
    return K
def enc_word(w, K):
    code, parts = E1.enc_word(w, K)
    if parts == ('nom',): return code, parts
    on, g, ev, end = parts
    pre = on + g + ev
    if end in K['cfg']['legal_finals'] and pre and pre[-1] not in 'aoeiy':
        end = K['cfg']['legal_vowel'] + end
    code = re.sub(r'e{4,}', 'eee', pre + end)
    return code, (on, g, ev, end)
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
def lookup_forms(v, K):
    forms = [v]
    if K['cfg'].get('dy_merge') and len(v) > 2 and v.endswith('dy'): forms.append(v[:-2] + 'y')
    return forms
def decrypt(vwords, K, idx):
    pre = next((c[:-1] for l, c in K['nom'].items() if c.endswith('+')), None)
    res = []
    for v in vwords:
        cands = []
        for f in lookup_forms(v, K):
            if f in idx: cands += [(w, n, '') for w, n in idx[f].most_common(4)]
            if pre and f.startswith(pre) and f[len(pre):] in idx:
                cands += [('et ' + w, n, 'fused') for w, n in idx[f[len(pre):]].most_common(3)]
        if pre and v == pre: cands.append(('et', 999, ''))
        cands.sort(key=lambda x: -x[1]); res.append((v, cands))
    return res
