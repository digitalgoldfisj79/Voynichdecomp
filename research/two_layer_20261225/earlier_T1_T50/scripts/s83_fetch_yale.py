"""T14 step 0: fetch the approved page images (Yale IIIF, width 1700) for the 73 pages in work/T14_pages.json, one request per distinct image, one at a time.
Usage: python3 -I s83_fetch_yale.py"""
import json, os, subprocess, time, hashlib
P = json.load(open('work/T14_pages.json')); D = 'ext3/yale_1700/'; svc = {}
for f, p in P.items(): svc.setdefault(p['service'], []).append(f)
if os.path.exists(D + 'f79v.jpg'): os.replace(D + 'f79v.jpg', D + '1006217.jpg')
man = {}
for i, (s, fs) in enumerate(sorted(svc.items())):
    p = f'{D}{s}.jpg'
    for k in range(3):
        if os.path.exists(p) and os.path.getsize(p) > 50000: break
        r = subprocess.run(['curl', '-sS', '-m', '90', '-o', p, '-w', '%{http_code} %{content_type}', f'https://collections.library.yale.edu/iiif/2/{s}/full/1700,/0/default.jpg'], capture_output=True, text=True)
        if not r.stdout.startswith('200 image/jpeg'): print('retry', s, fs, r.stdout, r.stderr[:120]); time.sleep(4); os.path.exists(p) and os.remove(p); continue
        time.sleep(0.4)
    ok = os.path.exists(p); man[s] = dict(pages=fs, bytes=os.path.getsize(p) if ok else 0, sha256=hashlib.sha256(open(p, 'rb').read()).hexdigest() if ok else None)
json.dump(man, open('work/T14_images.json', 'w'), indent=0)
print('images', sum(1 for v in man.values() if v['sha256']), 'of', len(svc), '| total MB', round(sum(v['bytes'] for v in man.values()) / 1e6, 1), '| missing', [v['pages'] for v in man.values() if not v['sha256']])
print('fingerprints against the 12 December record:', man[1006217]['sha256'][:8], man[1006220]['sha256'][:8], '(record 7503fdf6, e9202d0e)')
