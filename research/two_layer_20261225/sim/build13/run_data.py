"""T138: what the page shows of the 1,000 books, from work/t138/sum.json -> run.json"""
import json,re,collections,csv
B='/home/claude/fresh_20261223/'; S=json.load(open(B+'work/t138/sum.json'))
L=['Forbidden letter pairs (the manuscript has one)','Letter pairs that are avoided','k over t: after qo and after o','How a run of i is closed','ed followed by y','End of a vord fits the next one’s start','End fits the start two vords on','End of a line fits the next line','23 pairs of neighbours he seeks','17 pairs of neighbours he shuns','Same vord next door','Same vord two back','Same vord 2 to 5 back','Same vord 6 to 16 back','Same vord 17 to 64 back','Look-alike vords share a side','Opening sign by place in the line','Closing sign by place in the line','Line opens like the line above','After q above, ch or sh','After y above, d or o','Paragraph opens with a tall sign','Paragraph start: t over k','Paragraph start: p over f','Long vords near long vords',
'Surprise in the spelling','A letter and the one three on','Letters not used twice in a vord','Length of a vord and its first letter','Vords one letter apart','Common vords have more look-alikes','New vords keep coming','Vords known from the other half','A vord tells about the next','Common vords come in clusters','Vords tied to parts of the book','Common vords keep company','First lines of paragraphs differ','First vord longer than the second','Next-door sides are alike','Fuller lines have shorter vords']
assert len(L)==len(S['rows'])==41; r=[]
for n,(k,m,lo,hi,mid,i) in zip(L,S['rows']): r.append([n,*[float(f'{x:.4g}') for x in (m,lo,hi,mid)],i,2 if hi==lo else round((m-mid)/((hi-lo)/3.92),1)])
r.sort(key=lambda x:abs(x[6])); r=[x[:6] for x in r]; out=[x for x in r if not x[5]][::-1]; ins=[x for x in r if x[5]]
OK=re.compile('[a-wyz]+'); LAY=list(csv.DictReader(open(B+'review_v1/pack1/texts/layout.tsv'),delimiter='\t')); T=[l.split() for l in open(B+'review_v1/pack1/texts/manuscript.txt').read().split('\n')[:len(LAY)]]
KEY={'Herbal A':'herbalA','Herbal B':'herbalB','Astronomy':'astro','Text and marginalia':'text','Zodiac':'zodiac','Baths':'baths','Rosettes':'rosettes','Pharmaceutical':'pharma','Stars':'stars'}; C=collections.defaultdict(collections.Counter)
for a,l in zip(LAY,T):
    for w in l:
        if OK.fullmatch(w): C['all'][w]+=1; C[KEY[a['section']]][w]+=1
top={k:[[w,round(1000*v/sum(c.values()),2)] for w,v in c.most_common(12)] for k,c in C.items()}
f=lambda x,d=0:f'{x:,.{d}f}'; n=len(ins)
W=json.load(open(B+'work/t138/bound.json')); D=dict(lead=f"One book is the running text of all nine sections: {f(S['n']/S['N'])} vords. A thousand were written with fresh dice and fresh German, and each was measured {len(r)} ways. Score any one of those books against the rest and it fits on {W[0]} to {W[2]} of the {len(r)}. The manuscript fits on {n}. It is not one of this machine’s books.",
 big=[[f"{n} of {len(r)}",'measures where the manuscript sits inside the middle 95% of the books'],[f"{S['held'][0]} of 25",f"grammar checks held by a typical book; never fewer than {S['held'][1]}, never more than {S['held'][2]}"],['100%','of the notes read back, in every book'],[f"{100*S['real']:.0f}%",'of a typical book is vords that the manuscript really has'],[f(S['th'],2),'throws for each vord'],[f(S['lk'],2),'look-ups for each vord']],rows=out+ins,top=top)
json.dump(D,open('run.json','w'),ensure_ascii=False,separators=(',',':')); print(n,'inside;',len(json.dumps(D))//1024,'KB'); print(D['lead']); print(D['big'])
