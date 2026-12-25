"""ReF v1.0.2 CorA-XML -> diplomatic word lines (manuscript lines from <layoutinfo>), tokens assigned to the line of their first
diplomatic part; parts joined. Selection: header time in TIMES and medium == Handschrift. Usage: python3 -I ref_parse.py REFDIR TIMES OUTPKL"""
import sys, os, re, glob, pickle
import xml.etree.ElementTree as ET
refdir, times, out = sys.argv[1], set(sys.argv[2].split(';')), sys.argv[3]
docs = []
for f in sorted(glob.glob(os.path.join(refdir, '*', '*.xml'))):
    h = open(f, encoding='utf-8').read(8000)
    t = re.search(r'^time: *(.*)$', h, re.M); m = re.search(r'^medium: *(.*)$', h, re.M)
    if not t or t.group(1).strip() not in times or not m or m.group(1).strip() != 'Handschrift': continue
    root = ET.parse(f).getroot()
    order, tok_of, utf = [], {}, {}
    for tok in root.iter('token'):
        for d in tok.findall('tok_dipl'):
            order.append(d.get('id')); tok_of[d.get('id')] = tok.get('id'); utf[d.get('id')] = d.get('utf') or ''
    pos = {d: i for i, d in enumerate(order)}
    lines, seen = [], set()
    for ln in root.iter('line'):
        a, _, b = ln.get('range').partition('..'); b = b or a
        if a not in pos or b not in pos: continue
        words = []
        for d in order[pos[a]:pos[b] + 1]:
            t_id = tok_of[d]
            if t_id in seen:
                continue
            seen.add(t_id)
            words.append(''.join(utf[x] for x in order if False) or None)
            words[-1] = t_id
        if words: lines.append(words)
    # resolve token ids to joined diplomatic text
    parts = {}
    for d in order: parts.setdefault(tok_of[d], []).append(utf[d])
    lines = [[''.join(parts[t]) for t in L] for L in lines]
    hdr = lambda k: (re.search(rf'^{k}: *(.*)$', h, re.M) or [None, ''])[1].strip()
    docs.append(dict(id=os.path.basename(f)[:-4], time=t.group(1).strip(), genre=hdr('genre'), ttype=hdr('text-type'), title=hdr('text'), lines=lines))
pickle.dump(docs, open(out, 'wb'))
print('docs', len(docs), 'lines', sum(len(d['lines']) for d in docs), 'tokens', sum(len(l) for d in docs for l in d['lines']))
