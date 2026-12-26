"""T147: write the two frozen cards out as plain data; from here on only these files are read"""
import pickle, json, hashlib, i01_design as D, random
Ys=pickle.load(open('/home/claude/gen2/work/i01.pkl','rb')); O='/home/claude/gen2/out/'
for nm,k in (('joined_card_v1','four blocks'),('joined_card_v1_plain','no blocks (control)')):
    Y=Ys[k]; d=dict(name=nm,blocks=Y.blocks,endings=Y.E,rows=[list(m) for m in Y.rows],card={f'{p}|{b}':{json.dumps(m,ensure_ascii=False):f for m,f in v.items()} for (p,b),v in Y.R.items()},rhymes=list(Y.rh),words=Y.W); s=json.dumps(d,ensure_ascii=False,sort_keys=True); open(O+nm+'.json','w').write(s); print(nm,hashlib.sha256(s.encode()).hexdigest(),'cells',Y.cells)
