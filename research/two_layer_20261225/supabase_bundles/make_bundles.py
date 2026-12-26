"""Readable bundles and one full zip (base64 text) of the files that go to Supabase handoff_docs. Run from research/two_layer_20261225."""
import glob, hashlib, io, zipfile, base64, os, json
sha=lambda b:hashlib.sha256(b).hexdigest()
def text(name,files,head):
    o=[head,'','Files ('+str(len(files))+'), each between its own BEGIN and END line, with the SHA-256 of the file as on GitHub:']+[f'  {sha(open(f,"rb").read())}  {f}' for f in files]
    for f in files: o+=['',f'===== BEGIN {f} =====',open(f,encoding='utf8').read().rstrip('\n'),f'===== END {f} =====']
    open(f'supabase_bundles/{name}','w',encoding='utf8').write('\n'.join(o)+'\n')
K='kinds_and_places_v1/'
text('kinds_and_places_v1_CODE.txt',[K+'README.md']+sorted(glob.glob(K+'scripts/*')),'Kinds and Places v1 (T144, frozen 26 Dec 2026): all code, including the variants tried and dropped (g11 to g26).')
big={K+'work/kp_books_20.json.gz',K+'results/Scribe_pack_Kinds_and_Places_v1.pdf'}
text('kinds_and_places_v1_TABLES.txt',[f for f in sorted(glob.glob(K+'results/*')+glob.glob(K+'work/*')) if f not in big],'Kinds and Places v1 (T144): result tables, about 100 variants with their scores, unseen passages, answer key, prompts and reader outputs.')
text('joined_card_T145_T146.txt',sorted(glob.glob('joined_T145/*')),'The joined card (T145) and the joined card with a die (T146, DROPPED): code. Design half only, nothing frozen. Results are in the log.')
text('baseline_v1_DOCS.txt',sorted(glob.glob('baseline_v1/*')),'Baseline v1 (frozen 25 Dec 2026), unchanged: rules, scorecard, settings, hashes. The engine and tables are in the zip.')
fs=set(glob.glob(K+'**/*',recursive=True)+glob.glob('joined_T145/*')+glob.glob('baseline_v1/*')+['README.md','RESULTS_fresh_20261223.md','restore.sh'])
for l in open('baseline_v1/SHA256SUMS.txt'):
    p=l.split()
    if len(p)==2 and len(p[0])==64: fs.add(os.path.normpath(p[1] if os.path.exists(p[1]) else os.path.join('baseline_v1',p[1])))
miss=[f for f in fs if not os.path.exists(f)]; print('missing',miss); b=io.BytesIO(); z=zipfile.ZipFile(b,'w',zipfile.ZIP_DEFLATED,compresslevel=9)
for f in sorted(fs):
    if os.path.isfile(f): z.writestr(zipfile.ZipInfo(f,(2026,12,26,0,0,0)),open(f,'rb').read(),zipfile.ZIP_DEFLATED)
z.close(); open('supabase_bundles/everything_T144_T146_and_baseline_v1.zip.b64','w').write(base64.b64encode(b.getvalue()).decode()); print('zip',len(b.getvalue()),sha(b.getvalue()),len(z.namelist()))
