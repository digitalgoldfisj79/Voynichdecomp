"""put the page together: python3 make.py -> ../Voynich_scribe_simulator.html"""
import base64,json
b=lambda f:base64.b64encode(open(f,'rb').read()).decode(); u=lambda f:'data:image/webp;base64,'+b(f)
p=open('page.html').read().replace('{{BAND}}',open('band.html').read()).replace('{{RUNJS}}',open('run.js').read()); F=json.load(open('figures.json')); F={k:dict(ms=[round(x,5) for x in v['ms']],de=[round(x,5) for x in v['de']]) for k,v in F.items()}
for k,v in dict(VHAND=b('vhand.woff2'),BOOKHAND=b('bookhand.woff2'),OAK=u('oak.webp'),PARCH=u('parch.webp'),INK=u('plant_ink.webp'),PAINT=u('plant_paint.webp'),DATA=open('data0.json').read(),PEN=open('pen.json').read(),FIG=json.dumps(F),ENGINE=open('engine.js').read(),RUN=open('run.json').read()).items(): assert '{{'+k+'}}' in p,k; p=p.replace('{{'+k+'}}',v)
assert '{{' not in p.split('<script>')[0]; open('Voynich_scribe_simulator.html','w').write(p); print(len(p)//1024,'KB')
