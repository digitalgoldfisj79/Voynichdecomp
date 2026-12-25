"""T78 step 1: ReF XML -> plain lists of (id, spelling, ascii, dictionary form, tag), one pickle a book. No Voynich text opened."""
import tarfile, io, xml.etree.ElementTree as ET, os, pickle, collections
B = '/home/claude/fresh_20261223/'; os.makedirs(B + 'work/t78', exist_ok=True); WANT = set('F001 F073 F081 F116 F120 F167 F205 F292'.split())
with tarfile.open(B + 'ext_ref/ReF-v1.0.2.tar.gz', 'r|gz') as t:
    for m in t:
        k = m.name.split('/')[-1][:-4]
        if k not in WANT or not m.isfile(): continue
        r = ET.parse(io.BytesIO(t.extractfile(m).read())).getroot(); out = []; shift = [(x.tag, x.attrib.get('range')) for s in r.iter('shifttags') for x in s]; first = None
        for tk in r.iter('token'):
            dip = ''.join(d.attrib.get('utf', '') for d in tk.findall('tok_dipl')); an = tk.findall('tok_anno') or [None]
            for a in an:
                g = {c.tag: c.attrib.get('tag', '') for c in a} if a is not None else {}
                if first is None and g: first = ET.tostring(a)[:400]
                out.append((tk.attrib['id'], dip, a.attrib.get('ascii', '') if a is not None else '', g.get('lemma', ''), g.get('pos', '') or g.get('posLemma', '')))
        pickle.dump(dict(tokens=out, shift=shift, header=r.findtext('header') or ''), open(B + f'work/t78/{k}.pkl', 'wb'))
        print(k, 'words', len(out), 'with dictionary form', round(sum(bool(x[3].strip()) for x in out) / len(out), 3), 'with tag', round(sum(bool(x[4]) for x in out) / len(out), 3), collections.Counter(a for a, _ in shift), first, flush=True)
