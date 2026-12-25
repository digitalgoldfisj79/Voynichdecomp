"""T116 engine = T115 'nocontact' with (1) repaired word lists, (2) no more words than endings, (3) the page's own fronts taken off a printed row (PF_ROW). Load with SECN set and PF_ROW, NEWLISTS defined."""
import os
_src=open('/home/claude/fresh_20261223/scripts/t115_gen12.py').read().split("\nif __name__")[0].replace("ARGV=list(sys.argv)","ARGV=['x','%s','x']"%os.environ['SECN'])
assert _src.count("cell('any',c_,a,b)")==1
_src=_src.replace("cell('any',c_,a,b)","cell(PF_ROW,c_,a,b)"); exec(_src)
if NEWLISTS: T9.update(pickle.load(open(BASE+'work/t116_counts.pkl','rb')))
o=parse([l for l in open(BASE+'work/t115_final_dials.txt') if l.startswith('nocontact ')][0].split()[1:]); o=dict(o,n=min(len(tables(0,o)[1]),len(tables(1,o)[1])) if NEWLISTS else o['n'])
