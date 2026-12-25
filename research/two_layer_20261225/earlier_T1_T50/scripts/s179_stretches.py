"""T31: herbal A lines as stretches of writing, split where the transcription marks a drawing (<->).  stretches(layer) -> list of dict(page, line, first (paragraph-first), last (paragraph-last), S = [[vord units...] per stretch])
Comma (uncertain space) is read as a space, the convention of the slim layers used all day."""
import re, sys, os, collections; os.chdir('/home/claude')
UNIT = re.compile(r'c[ktpf]h|ch|sh|[a-z]'); FILES = dict(ZL='dl_gpt/slots/input/ZL3b.txt', IT='dl_gpt/slots/input/IT2a.txt')
def clean(t):
    t = re.sub(r'<!.*?>', '', t); t = re.sub(r'\{([^{}]*)\}', lambda m: re.sub(r"[^a-z]", '', m.group(1)), t)          # {cto} -> cto, {c'o} -> co
    t = re.sub(r'\[([^\[\]:]*):[^\[\]]*\]', r'\1', t); t = re.sub(r'@\d+;', '', t); return t                              # [a:b] -> first reading
def stretches(layer, pages=None):
    out = []; keep = False
    for l in open(FILES[layer], encoding='utf-8', errors='replace'):
        m = re.match(r'<(f\w+)>\s+<!(.*)>', l)
        if m: pg = m.group(1); at = dict(re.findall(r'\$(\w)=(\S)', m.group(2))); keep = at.get('I') == 'H' and at.get('L') == 'A'; continue
        m = re.match(r'<(f\w+)\.(\w+),(.)(P\w)>\s+(.*)', l)
        if not m or not keep: continue
        if pages is not None and m.group(1) not in pages: continue
        raw = m.group(5); t = clean(raw.replace('<->', '|').replace('<~>', '|')); t = re.sub(r'<%>|<\$>|<[^>]*>', '', t); S = [[UNIT.findall(re.sub(r'[^a-z?]', '', w)) for w in re.split(r'[.,\s]+', p) if re.sub(r'[^a-z?]', '', w)] for p in t.split('|')]
        S = [[w for w in s if w] for s in S]; S = [s for s in S if s]
        if S: out.append(dict(page=m.group(1), line=m.group(2), first='<%>' in raw, last='<$>' in raw, S=S))
    return out
if __name__ == '__main__':
    src = open('scripts/s147_row_test.py').read().split("rg = np.random.default_rng(20262600")[0]; ns = {'__name__': 'R'}; sys.argv = ['x', 'real']; exec(compile(src, 's147', 'exec'), ns)
    base = {}; [base.setdefault(p, []).append(ws) for p, _, ws in ns['herbalA']('ZLZB')]
    for lay in FILES:
        R = [r for r in stretches(lay) if r['page'] in base]; n = lambda r: sum(map(len, r['S'])); g = [r for r in R if len(r['S']) > 1]; print(f"{lay}: pages {len({r['page'] for r in R})}, lines {len(R)}, vords {sum(n(r) for r in R)}, lines with a drawing in them {len(g)}, on {len({r['page'] for r in g})} pages; stretches per line {dict(collections.Counter(len(r['S']) for r in R))}; paragraph-first {sum(r['first'] for r in R)}, paragraph-last {sum(r['last'] for r in R)}")
        a = [len(r['S'][0]) for r in g]; b = [len(s) for r in g for s in r['S'][1:]]; print('   vords before the first drawing', sorted(collections.Counter(a).items()), '| vords in later stretches', sorted(collections.Counter(b).items()))
        print('   vords scored: 2nd or later in a later stretch, not last in the line', sum(max(0, len(s) - 1 - (s is r['S'][-1])) for r in g for s in r['S'][1:]), '| of those with whole line of 5+', sum(max(0, len(s) - 1 - (s is r['S'][-1])) for r in g if n(r) >= 5 for s in r['S'][1:]))
    tot = sum(len(w) for w in base.values()); print('slim ZLZB: pages', len(base), 'lines', sum(len(v) for v in base.values()), 'vords', sum(len(w) for v in base.values() for w in v))
