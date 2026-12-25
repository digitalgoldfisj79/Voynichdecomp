import sys,os,json; sec='herbalB'; os.environ['SECN']=sec
src=open('/home/claude/fresh_20261223/scripts/t115_gen12.py').read().split("\nif __name__")[0].replace("ARGV=list(sys.argv)","ARGV=['x','%s','x']"%sec); exec(src)
D_=[l for l in open(BASE+'work/t115_final_dials.txt') if l.startswith('nocontact ')][0].split()[1:]; o=parse(D_); res,strip,ft,bt,oj,cj,cells=tables(0,o)
c=collections.Counter(); bs=BOOK[0]; q={b:[l for l,p,_ in T9[b] if p in('noun','verb','adj')] for b in bs}; [c.update({w:x/len(q[b])/len(bs) for w,x in cnt(q[b]).items()}) for b in bs]; words=[w for w,_ in c.most_common(o['n'])]
print('cells',cells,'fillers',res); print('strip',list(zip(words,strip))); print('ft',ft); print('bare',cj)
for (r,k),d in sorted(bt.items()):
    if r!='any': print(r,k,[d[t] for t in sorted(d)])
print('longest front',max((f for (r,k),d in bt.items() if r!='any' for f in d.values()),key=len)); ln=[len([w for w in l if WOK.fullmatch(w)]) for pg in C.PG for l in pg]; print('vords a line',np.percentile(ln,[25,50,75])); print({k:o[k] for k in o})
json.dump(dict(words=words,strip=strip,fillers=res,ft=ft,bare=cj,fronts={f'{r}|{k}':[d[t] for t in sorted(d)] for (r,k),d in bt.items() if r!='any'}),open(BASE+'work/t116_tables.json','w'))
G=T9['GART 1487 full']; print(G[:12])
