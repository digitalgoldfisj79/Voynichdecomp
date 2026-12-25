"""T122: tables with m kept for the line end. python3 t122_tables.py SEC ROWS(R4|R5) -> work/t122_SEC_ROWS.json. As t119_tables.py but counted on text with final m read as r and vords in g left out."""
import sys,re; NEW_ROWS=sys.argv[2]; B_='/home/claude/fresh_20261223/'; s=open(B_+'scripts/t119_tables.py').read()
def r(a,b):
    global s
    assert s.count(a)==1,(s.count(a),a); s=s.replace(a,b)
r("o=dict(o,n=60); o=dict(o,n=min(","REAL=HL; mm=lambda w:(lambda x:'?' if 'm' in x or 'g' in x else x)(re.sub('m$','r',w))\nHL=[[(f,[(p,[mm(w) for w in l]) for p,l in ls]) for f,ls in h] for h in REAL]\no=dict(o,n=60,rows=NEW_ROWS,frows=NEW_ROWS); o=dict(o,n=min(")
r("for p,l in ls],[' '.join(l) for _,l in ls]) for f,ls in HL[h]]","for p,l in ls],[' '.join(l) for _,l in ls]) for f,ls in REAL[h]]")
r("work/t119_{NEW}.json","work/t122_{NEW}_{NEW_ROWS}.json"); s=s[:s.index("; same=''")]+"\nh=out['halves']; print(f\"{NEW:9s} {NEW_ROWS} words {o['n']} entries {[x['cells'] for x in h]} counted on {[x['counted'] for x in h]} rows {list(h[0]['ft'])} m or g left {sum(e[-1] in 'mg' for x in h for e in x['strip']+x['fillers'])}\")\n"
exec(s)
