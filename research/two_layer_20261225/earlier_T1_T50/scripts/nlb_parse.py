"""Nuremberg Letterbooks (Zenodo 10.5281/zenodo.13881575) diplomatic-regularised PAGE XML -> page/line text with expansions.
Usage: python3 -I nlb_parse.py ROOT OUTPKL"""
import sys, os, re, glob, pickle
import xml.etree.ElementTree as ET
NS = {'p': 'http://schema.primaresearch.org/PAGE/gts/pagecontent/2013-07-15'}
ro = lambda el: int(re.search(r'index:(\d+)', el.get('custom', 'index:0')).group(1)) if re.search(r'index:(\d+)', el.get('custom', '')) else 0
root, out = sys.argv[1:3]
pages = []
for band in ('Band2', 'Band3', 'Band4', 'Band5'):
    files = sorted(glob.glob(os.path.join(root, 'diplomatic-regularised', band, '*.xml')), key=lambda f: int(re.sub(r'\D', '', os.path.basename(f)) or 0))
    for f in files:
        try: tree = ET.parse(f)
        except ET.ParseError: continue
        lines = []
        for reg in sorted(tree.getroot().iter('{%s}TextRegion' % NS['p']), key=ro):
            for tl in sorted(reg.findall('p:TextLine', NS), key=ro):
                te = tl.find('p:TextEquiv/p:Unicode', NS)
                if te is None: continue
                txt = ''.join(te.itertext()).strip()
                if txt: lines.append(txt)
        if lines: pages.append(dict(band=band, file=os.path.basename(f), lines=lines))
pickle.dump(pages, open(out, 'wb'))
print('pages', len(pages), 'lines', sum(len(p['lines']) for p in pages), 'chars', sum(len(l) for p in pages for l in p['lines']))
