"""T130 check: the printed-rules scribe (t130_scribe.py), fed build11's throws by place, must write every vord the same on every half-0 page, and every note must read back in order."""
import json,sys,collections; sys.path.insert(0,'/home/claude/fresh_20261223/scripts'); import t130_scribe as S
W='/home/claude/fresh_20261223/work/'; L=json.load(open(W+'t130_engine_log.json')); TB={}
res=collections.defaultdict(lambda:[0,0,0,0,0,0,0]); bad=[]; skipped=collections.Counter()
for p in L:
    s=p['sec']; TB.setdefault(s,json.load(open(W+f't130_print_{s}.json'))); T=TB[s]
    th={json.dumps(k):tuple(v) for k,v in p['throws']}; cl={json.dumps(k):v for k,v in p['closes']}; used=set(); miss=[]; cu=set()
    def throw(key):
        k=json.dumps(list(key))
        if k not in th: miss.append(k); return (1,2)
        used.add(k); return th[k]
    def close(key):
        k=json.dumps(list(key))
        if k not in cl: miss.append('close '+k); return False
        cu.add(k); return cl[k]
    out,nx=S.page(T,[tuple(x) for x in p['lines']],p['notes'],throw,close)
    a=[w for l in out for w in l]; b=[w for l in p['out'] for w in l]
    diff=sum(x!=y for x,y in zip(a,b))+abs(len(a)-len(b))
    ok=S.readback(T,out)==p['notes'][:nx] and nx==p['used'] and p['back']==p['notes'][:p['used']]
    un=[json.loads(k) for k in th if k not in used]; skipped.update(k[0] for k in un)
    r=res[s]; r[0]+=1; r[1]+=len(b); r[2]+=diff; r[3]+=nx; r[4]+=0 if ok else 1; r[5]+=len(un); r[6]+=len(miss)+len(set(cl)-cu)
    if (diff or not ok or miss or set(cl)-cu) and len(bad)<8: bad.append(dict(sec=s,folio=p['folio'],seed=p['seed'],diff=diff,readback=ok,asked_not_thrown=miss[:3],closes_not_asked=list(set(cl)-cu)[:3],first=[(x,y) for x,y in zip(a,b) if x!=y][:3]))
rows=[['section','pages','vords','vords different','notes','pages read back wrong','engine throws not taken','throws or closes asked wrongly']]
for s,r in res.items(): rows.append([s,*r])
rows.append(['all',*[sum(r[i] for r in res.values()) for i in range(7)]])
for x in rows: print(*x,sep='\t')
print('rules that fired:',sorted(S.FIRED.items()))
print('throws the engine made that the printed scribe does not need, by kind:',dict(skipped))
for x in bad: print('BAD',x)
import csv; csv.writer(open('/home/claude/fresh_20261223/T130_printed_rules_check.csv','w')).writerows(rows)
