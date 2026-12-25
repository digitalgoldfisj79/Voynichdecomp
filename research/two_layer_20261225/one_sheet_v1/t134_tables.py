"""T134: one set of tables for several sections. python3 t134_tables.py TAG SEC,SEC,... -> work/t134_TAG.json {halves:[{fillers,strip,ft,fronts,bare,cells,counted}]}
Same code and settings as the baseline tables (t122_tables.py R4); only the counted text is pooled: half k is written from the other halves of all the sections named."""
import sys,os,json; TAG,SL=sys.argv[1],sys.argv[2].split(','); B_='/home/claude/fresh_20261223/'; os.environ['SECN']='stars'; NEWLISTS=True; PF_ROW='other'; BASE_=B_; exec(open(B_+'scripts/t116_lib.py').read())
mm=lambda w:(lambda x:'?' if 'm' in x or 'g' in x else x)(re.sub('m$','r',w)); HL=[[],[]]
for s in SL:
    d=json.load(open(B_+f'work/t122_{s}_R4.json'))
    for k,h in enumerate(d['halves']): HL[k]+=[(s+':'+f,[(bool(p),[mm(w) for w in t.split(' ')]) for (p,m),t in zip(ls,tx)]) for f,g,ls,tx in h['pages']]
CACHE.clear(); UU.clear(); o=dict(o,n=60,rows='R4',frows='R4'); out=dict(tag=TAG,sections=SL,halves=[])
for h in (0,1):
    res,strip,ft,bt,oj,cj,cells=tables(h,o); out['halves'].append(dict(fillers=list(res),strip=list(strip),ft=ft,bare=cj,cells=cells,fronts={f'{r}|{k}':[d[t] for t in range(18)] for (r,k),d in bt.items() if r!='any'},counted=sum(len(l) for _,ls in HL[1-h] for _,l in ls)))
json.dump(out,open(B_+f'work/t134_{TAG}.json','w'))
if TAG.startswith('same_'):
    a=json.load(open(B_+f'work/t122_{SL[0]}_R4.json'))['halves']; print('same as the baseline tables:',all(json.dumps([x[k] for k in('fillers','strip','ft','bare','fronts')])==json.dumps([y[k] for k in('fillers','strip','ft','bare','fronts')]) for x,y in zip(a,out['halves'])))
print(TAG,'entries',[h['cells'] for h in out['halves']],'strip',[len(h['strip']) for h in out['halves']],'counted on',[h['counted'] for h in out['halves']],'fillers',out['halves'][0]['fillers'])
