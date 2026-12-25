"""independent reader: gets the finished text, the strip and the list of filler endings; knows nothing of dice, fronts or run-ons. Rule: find the last bench or tall sign; the ending starts at the first a o e y after it; cut it after its first closing letter; on the strip = a note, on the filler list = nothing."""
import re,sys,os
ARGV_=list(sys.argv); sec=ARGV_[1]; os.environ['SECN']=sec
src=open('/home/claude/fresh_20261223/scripts/t115_gen12.py').read().split("\nif __name__")[0].replace("ARGV=list(sys.argv)","ARGV=['x','%s','x']"%sec); exec(src)
def ending(w):
    m=None
    for m in re.finditer(r'ckh|cth|cph|cfh|ch|sh|[ktpf]',w): pass
    i=m.end() if m else 0; j=next((k for k in range(i,len(w)) if w[k] in 'aoey'),None); return w[j:] if j is not None else None
def reader(PG,strip_of,names):
    out={}; bare=reader.bare=[]
    for f,pg in zip(names,PG):
        strip,res=strip_of[f]; S={e:i for i,e in enumerate(strip)}; got=[]; unk=0
        for l in pg:
            for w in l:
                e=ending(w)
                if e is None: bare.append(w); continue
                a=cut(e)[0]
                if a in S: got.append(S[a])
                elif a not in res and not a.endswith("m"): unk+=1
        out[f]=(got,unk)
    return out
o=parse(ARGV_[2].split()); tab=[tables(h,o) for h in (0,1)]; so={f:(tab[h][1],set(tab[h][0])) for h in (0,1) for f,_ in HL[h]}
miss=false=tot=unk=seq=0; dup=0; per=[]
for i in range(5):
    W,st=build(o,112000+1000*20+i); R=reader(W,so,C.names)
    for f in C.names: k,(g,u)=build.key[f],R[f]; tot+=len(set(k)); miss+=len(set(k)-set(g)); false+=len(set(g)-set(k)); unk+=u; dup+=len(k)-len(set(k)); seq+=k==g; per.append(len(set(k)))
print(sec,'different notes',tot,'missed',miss,'false',false,'vords the reader could not place',unk,'bare vords (fillers)',len(reader.bare)*5,sorted(set(reader.bare)),'| notes said twice on a side',dup,'| sides where even the ORDER reads back',seq,'of',5*len(C.names),'| different notes a side, middle value',sorted(per)[len(per)//2],'| throws a vord',round(st['throws']/st['n'],2),'run-ons',round(st['run']/st['n'],3),'cells',tab[0][-1],tab[1][-1])
if len(ARGV_)>3:
    print('fillers',sorted(so[C.names[0]][1])); print('\n'.join(' '.join(l) for l in W[3][:8]))
