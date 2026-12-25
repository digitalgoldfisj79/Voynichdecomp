"""T37 step 1: copies of the Notation Three module and the frozen scorecard that take their manuscript section from the setting VSECTION (default herbal A, so the copies reproduce the originals), and the real pages of a section packed like a build so that every part of the card can be run on them.
Usage: python3 -I s280_rebase.py            -> scripts/s281_three_sec.py, scripts/s283_scorecard_sec.py, work/T37/real_<section>.pkl"""
import re, os, sys, pickle, importlib.util
os.chdir('/home/claude')
def patch(src, dst, pairs):
    s = open(src).read()
    for a, b, n in pairs: assert s.count(a) == n, (src, a, s.count(a)); s = s.replace(a, b)
    open(dst, 'w').write(s)
SEC = "(__import__('os').environ.get('VSECTION', 'herbal A'))"
patch('scripts/s138_notation_three.py', 'scripts/s281_three_sec.py', [("L.sections()['herbal A']", f"L.sections()[{SEC}]", 1),
      ("LEAD_E = ['e', 'ee', 'eod', 'eee']; LEAD_O = ['od', 'old', 'yd', 'ald', 'ord', 'os']", "LEAD_E = [x for x in os.environ.get('VLEADE', 'e,ee,eod,eee').split(',') if x]; LEAD_O = [x for x in os.environ.get('VLEADO', 'od,old,yd,ald,ord,os').split(',') if x]", 1)])   # the leaders can be set for another section
patch('scripts/s120_scorecard.py', 'scripts/s283_scorecard_sec.py', [("L.sections()['herbal A']", f"L.sections()[{SEC}]", 4)])
if __name__ == '__main__':
    sys.argv = ['x', 'none', '/dev/null', '400']; spec = importlib.util.spec_from_file_location('L', 'scripts/s26_order_ladder.py'); L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L); S = L.slim()['pages']; ok = lambda w: re.fullmatch(r'[a-z]+', w) is not None
    for sec in ('herbal A', 'herbal B'):
        pred = L.sections()[sec]; BUILT = []
        for f, Ls in S.items():
            if not pred(f): continue
            lines = []
            for r in Ls.values():
                t = (r.get('t') or {}).get('ZLZB')
                if not t: continue
                ws = [w for w in re.split(r'[ .]+', (r.get('s') or {}).get('ZLZB') or t) if w and ok(w)]
                if ws: lines.append(dict(pf=(r.get('u') or '').startswith('@'), vords=ws))
            if lines: BUILT.append(dict(source=f, plant=f, lines=lines))
        # Takahashi's own division of the same pages, for the join target (ZL's doubtful breaks inflate it: correction of 22 December)
        TK = []
        for f, Ls in S.items():
            if not pred(f): continue
            lines = []
            for r in Ls.values():
                t = (r.get('t') or {}).get('TTIA') or (r.get('t') or {}).get('TT')
                if not t: continue
                ws = [w for w in re.split(r'[ .]+', t) if w and ok(w)]
                if ws: lines.append(dict(pf=(r.get('u') or '').startswith('@'), vords=ws))
            if lines: TK.append(dict(source=f, plant=f, lines=lines))
        for tag, B in (('', BUILT), ('_tak', TK)): pickle.dump(dict(BUILT=B, SIGNS=['y'], LEADERS=[]), open(f"work/T37/real_{sec.replace(' ', '')}{tag}.pkl", 'wb')); print(sec, tag or 'ZL', 'pages', len(B), 'lines', sum(len(p['lines']) for p in B), 'vords', sum(len(l['vords']) for p in B for l in p['lines']))
