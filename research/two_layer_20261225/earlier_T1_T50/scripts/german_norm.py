"""Normalise period German diplomatic/OCR text to working spellings for counting (cipher-clerk view)."""
import re, unicodedata
WHOLE = {'vñ': 'vnd', 'vnnd': 'vnd', 'vn̄': 'vnd', 'vñd': 'vnd', 'dz': 'das', 'oð': 'oder', 'wz': 'was'}
def norm_de(w):
    w = w.lower().strip(".,;:·¶*/'’-—–()[]")
    if w in WHOLE: return WHOLE[w]
    w = w.replace('ð', 'der').replace('ſ', 's').replace('ꝛ', 'r').replace('ʒ', 'z').replace('ß', 'ss').replace('æ', 'ae')
    w = unicodedata.normalize('NFD', w)
    out = ''
    for i, ch in enumerate(w):
        if ch in ('\u0303', '\u0304', '\u0305'):       # tilde / macron = nasal n (Fraktur abbreviation)
            out += 'n'
        elif unicodedata.category(ch) == 'Mn':           # umlaut, ring, superscript e: drop
            continue
        else:
            out += ch
    out = re.sub(r'[^a-z]', '', out)
    return out
HYPH = ('⸗', '-', '=', '¬')
def dehyphen(text):
    """Rejoin words split at line end by a hyphen sign (Fraktur double hyphen ⸗ etc.)."""
    out = []; carry = ''
    for L in text.split('\n'):
        if '<<PAGE>>' in L: out.append(carry + L if carry else L); carry = ''; continue
        s = L.strip()
        if not s: continue
        s = carry + s; carry = ''
        if s.endswith(HYPH):
            parts = s[:-1].rsplit(' ', 1)
            if len(parts) == 2: out.append(parts[0]); carry = parts[1]
            else: carry = parts[0]
        else: out.append(s)
    if carry: out.append(carry)
    return '\n'.join(out)
def tokens(text):
    ws = []
    for L in dehyphen(text).split('\n'):
        if '<<PAGE>>' in L: continue
        for w in re.split(r'[\s·/]+', L):
            n = norm_de(w)
            if len(n) >= 1 and re.search(r'[aeiouy]', n) or n in ('vnd',):
                ws.append(n)
    return ws
