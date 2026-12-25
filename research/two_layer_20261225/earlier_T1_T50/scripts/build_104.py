"""Rebuild the 104-concept herbal vocabulary from two Drive files.
Inputs (plain CSV text): Herbal_92.csv  and  Herbal_bundles.csv
  (Drive folder 'Voynich Research (14-21 December 2026)').
104 = 77 medical topics + 10 plant materials + 5 preparation families (= Herbal_92.csv)
      + 12 administration terms (distinct values of Herbal_bundles.csv:administration_104).
Usage: python3 build_104.py Herbal_92.csv Herbal_bundles.csv out.csv
"""
import csv, io, sys, collections, pickle

def load(path):
    t = open(path, encoding='utf-8').read().replace('\ufeff', '').replace('\\_', '_')
    return list(csv.DictReader(io.StringIO('\n'.join(l.rstrip() for l in t.split('\n')))))

def main(p92, pbund, out):
    r92 = load(p92); rb = load(pbund)
    rows = []
    gname = {'med': 'medical topic', 'part': 'plant material', 'prep': 'preparation family'}
    for r in r92:
        g, c = r['concept'].split('/', 1)
        rows.append({'group': gname[g], 'concept': c, 'dictionary': r['dictionary'], 'short_dicta': r['short'],
                     'verse_macer': r['verse'], 'silvatico': r['silvatico'], 'simon': r['simon'],
                     'pseudo_apuleius': r['pa'], 'source': 'Herbal_92.csv'})
    adm = collections.Counter(x.strip() for r in rb for x in (r['administration_104'] or '').split('|') if x.strip())
    for c, n in sorted(adm.items()):
        rows.append({'group': 'administration', 'concept': c, 'dictionary': '', 'short_dicta': '', 'verse_macer': '',
                     'silvatico': '', 'simon': '', 'pseudo_apuleius': n,
                     'source': 'Herbal_bundles.csv (remedy count, 419 PA remedies)'})
    pickle.dump(rows, open(out + '.pkl', 'wb'))
    with open(out, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    cnt = collections.Counter(r['group'] for r in rows)
    print(dict(cnt), 'total', len(rows))
    assert len(rows) == 104, len(rows)

if __name__ == '__main__':
    main(*sys.argv[1:4])
