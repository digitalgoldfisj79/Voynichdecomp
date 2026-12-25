"""T6 bounding: run-to-run spread of GLUE (four fields, pieces of at most three units). Herbal A with the page halves swapped and with
three other page splits; generator seeds 2-5; and the fitted piece lists of herbal A.   Usage: python3 -I s52_fields_spread.py OUTJSONL"""
import sys, json, random, collections
OUT = sys.argv[1]; src = open('scripts/s51_fields.py').read().split("if __name__ == '__main__':")[0]
sys.argv = [sys.argv[0], 'vms', '/dev/null', '0.5', '3']; ns = {'__name__': 'F'}; exec(compile(src, 's51_head', 'exec'), ns); L, U, run = ns['L'], ns['U'], ns['run']
pages = L.vms_pages(L.sections()['herbal A']); flat = lambda ps: [U(w) for p in ps for ln in p for w in ln if not w.startswith('?')]
with open(OUT, 'w') as fh:
    put = lambda r: (fh.write(json.dumps(r) + '\n'), fh.flush())
    put(run('VMS', 'herbal A, halves swapped', flat(pages[1::2]), flat(pages[0::2]), None, seed=20267400))
    for k in range(3):
        idx = list(range(len(pages))); random.Random(20267410 + k).shuffle(idx); h = len(idx) // 2; put(run('VMS', f'herbal A, random page split {k + 1}', flat([pages[i] for i in idx[:h]]), flat([pages[i] for i in idx[h:]]), None, seed=20267420 + k))
    for s in (2, 3, 4, 5):
        ts = [U(w) for l in open(f'work/timm_herbal/herbal_selfcite_seed{s}.txt') for w in l.split()][:7000]; tr, te, _ = ns['split'](ts); put(run('GEN', f'self-citation generator, herbal-tuned s{s}', tr, te, None, seed=20267430 + s))
