"""T41: writes s321_three_half.py (from s281) and s322_notation_seven_half.py (from s311) so that the writer can take its COUNTS from one set of pages and its page LAYOUTS from another.
Env VCOUNT = comma list of folios to count on; VTMPL = comma list of folios whose line layouts are written on.  With neither set, nothing changes.  Every replacement must match exactly once."""
s = open('/home/claude/scripts/s281_three_sec.py').read()
R = [("SHEET = [sheet_of(f) for f, _ in REAL]", "_vc, _vt = __import__('os').environ.get('VCOUNT'), __import__('os').environ.get('VTMPL'); REALT = [x for x in REAL if not _vt or x[0] in _vt.split(',')]; REAL = [x for x in REAL if not _vc or x[0] in _vc.split(',')]\nSHEET = [sheet_of(f) for f, _ in REALT]"),
     ("for ln in pg if any(ok(w) for w in ln['words'])] for _, pg in REAL]", "for ln in pg if any(ok(w) for w in ln['words'])] for _, pg in REALT]")]
for a, b in R: assert s.count(a) == 1, (s.count(a), a[:60]); s = s.replace(a, b)
open('/home/claude/scripts/s321_three_half.py', 'w').write(s)
s = open('/home/claude/scripts/s311_notation_seven.py').read(); a = "'scripts/s281_three_sec.py'"; assert s.count(a) == 1; b = "BUILT = []; wstat = collections.Counter(); tick_used = collections.Counter()"; assert s.count(b) == 1
s = s.replace(b, "import os as _os\nif _os.environ.get('VDUMP'): pickle.dump(dict(PAGES=PAGES, TMPL=TMPL, SHEET=SHEET, use=dict(use)), open(_os.environ['VDUMP'], 'wb')); print('content dumped'); sys.exit()\n" + b)   # T45: hand the content (what each page is given to say, in source order) to the desk writer
open('/home/claude/scripts/s322_notation_seven_half.py', 'w').write(s.replace(a, "'scripts/s321_three_half.py'")); print('written')
