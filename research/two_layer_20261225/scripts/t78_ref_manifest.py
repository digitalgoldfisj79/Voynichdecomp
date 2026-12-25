"""T78 step 0: list the ReF texts by their own headers, without unpacking to disk."""
import tarfile, re, sys
rows = []
with tarfile.open('/home/claude/fresh_20261223/ext_ref/ReF-v1.0.2.tar.gz', 'r|gz') as t:
    for m in t:
        if not m.isfile() or not m.name.lower().endswith('.xml'): continue
        f = t.extractfile(m); h = f.read(9000).decode('utf-8', 'replace'); g = lambda k: (re.search(rf'^\s*{k}:\s*(.*)$', h, re.M) or [None, '-'])[1].strip()
        rows.append((m.name.split('/')[-1], m.size, g('text'), g('text-author'), g('text-type'), g('genre'), g('time'), g('date'), g('language-area'), g('medium')))
for r in sorted(rows): print(' | '.join(map(str, r)))
