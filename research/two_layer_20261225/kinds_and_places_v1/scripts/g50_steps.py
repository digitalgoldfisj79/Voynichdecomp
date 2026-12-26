"""T144: the scribe's steps per 100 vords, counted the same way for Baseline v1 (its printed rules, T130 throws, 570 page runs) and Kinds and Places v1 (20 books).
throw: dice thrown once (a pair, or one die). look-up: finding a place on the sheet. decision: a rule makes him look at something and choose. exception: a special rule overrides the plain path.
In Baseline v1 the checks on one throw (seven? double?) count as ONE decision, and all conditions for closing up as ONE, which favours it. Marking the notes in the passage beforehand is not counted for it."""
import json,sys,collections,re,csv; sys.path.insert(0,'/home/claude/gen2/scripts'); B='/home/claude/fresh_20261223/'; W=B+'work/'; N=collections.Counter()
s=open(B+'scripts/t130_scribe.py').read()
s=s.replace("x=fr[f'{row}|{kind}']","N['lookups']+=1; x=fr[f'{row}|{kind}']").replace("e=notes[nx]; nx+=1; note=True","e=notes[nx]; nx+=1; note=True; N['lookups']+=1; N['notes']+=1").replace("if e is None: e=ft[place]","if e is None: N['lookups']+=1; e=ft[place]")
s=s.replace("place='para' if (i==0 and para)","N['decisions']+=2; place='para' if (i==0 and para)")                       # which of four places? the last vord of the line?
s=s.replace("                    if above:\n                        u=","                    N['decisions']+=1\n                    if above:\n                        u=")        # is the ending above a filler?
s=s.replace("            if A+B==7:\n                f=cell","            N['decisions']+=1\n            if A+B==7:\n                f=cell")                            # seven or double?
s=s.replace("                o=first(above[0]); done=False","                N['decisions']+=2; o=first(above[0]); done=False")                        # what opens the line above; same house or q out of place?
s=s.replace("                ls=line[-1][-1]\n","                N['decisions']+=1; ls=line[-1][-1]\n")                                              # last letter before against this opening
s=s.replace("                ok=False\n","                N['decisions']+=1; ok=False\n")
g={'N':N}; exec(compile(s,'scribe_counted','exec'),g); TB={}; v=0
for p in json.load(open(W+'t130_engine_log.json')):
    T=TB.setdefault(p['sec'],json.load(open(W+f"t130_print_{p['sec']}.json"))); th={json.dumps(k):tuple(x) for k,x in p['throws']}; cl={json.dumps(k):x for k,x in p['closes']}
    def throw(k): N['throws']+=1; return th.get(json.dumps(list(k)),(1,2))
    def close(k): N['throws']+=1; return cl.get(json.dumps(list(k)),False)
    out,_=g['page'](T,[tuple(x) for x in p['lines']],p['notes'],throw,close); q=sum(map(len,out)); v+=q; assert [w for l in out for w in l]==[w for l in p['out'] for w in l]
F=g['FIRED']; ex=sum(x for k,x in F.items() if not k.startswith(('1: own','2: ending')) and not k.endswith(' no')); one={k:100*x/v for k,x in dict(N,exceptions=ex).items()}
import g30_book as K; st=K.sources(); sh={s:K.Sheet(x) for s,x in st.items()}; c=collections.Counter()
for i in range(20): c+=K.book(st,sh,1000+i)[1]
n=c['vords']; two=dict(throws=0,lookups=100*c['lookups']/n,decisions=100*c['decisions']/n,exceptions=100*c['exceptions']/n)
sheet1=[sum(len(x) for x in T['fronts'].values())+sum(len(x) for x in T['ft'].values())+len(T['fillers'])+6+60 for T in TB.values()]
words=[sum(len(x) for x in s.words.values()) for s in sh.values()]
two['decisions']+=200*c['syllables']/n   # a spelled syllable: which sound, which rhyme
R=[['per 100 vords','Baseline v1','Kinds and Places v1']]+[[k]+[round(a[k],1) for a in(one,two)] for k in('throws','lookups','decisions','exceptions')]
R+=[['all steps',round(sum(one[k] for k in('throws','lookups','decisions','exceptions')),1),round(sum(two.values()),1)],['vords that carry something',round(one['notes'],1),100.0],['words or numbers written down',round(one['notes'],1),round(100*c['items']/n,1)],
 ['entries on the desk, one section',max(sheet1),max(words)+0],['entries, whole book, counted from the manuscript',3550,0],['orders taken from the manuscript',0,3]]
R.append(['steps for each word written down',round(sum(one[k] for k in('throws','lookups','decisions','exceptions'))/one['notes'],1),round(sum(two.values())/(100*c['items']/n),1)])
for r in R: print(*r,sep=' | ')
print('Baseline v1: vords',v,{k:round(100*x/v,1) for k,x in F.items()}); print('sheet entries v1 by section',sheet1,'| words K&P',words)
csv.writer(open('/home/claude/gen2/out/T144_steps.csv','w')).writerows(R)
