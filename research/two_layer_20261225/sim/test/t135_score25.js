// T135: the 25 checks on the sides of one half. node t135_score25.js BOOKS.json HALF arm,arm,... OUT.csv   (scorer: t125_score.js, unchanged but for which books and which sides)
const fs=require('fs'), [,,F,HALF,ARMS,OUT]=process.argv; let s=fs.readFileSync('/home/claude/sim/test/t125_score.js','utf8');
globalThis.HF=fs.readFileSync('/home/claude/fresh_20261223/review_v1/pack1/texts/layout.tsv','utf8').split('\n').slice(1).filter(Boolean).map(l=>l.split('\t')).filter(r=>r[5]==='1').map(r=>r[4]);
globalThis.BK={}; for(const f of F.split(',')) Object.assign(BK,JSON.parse(fs.readFileSync(f)));
s=s.replace(/JSON\.parse\(fs\.readFileSync\([^)]*t124_books\.json[^)]*\)\)/,"JSON.parse(fs.readFileSync('/home/claude/sim/test/t124_books.json'))");
s=s.replace(/A=\{'by place':X\.byplace[\s\S]*?\}\)\}/,"A=Object.fromEntries('"+ARMS+"'.split(',').map(a=>[a,BK[a]||N[a]]))");
s=s.slice(0,s.indexOf("let R=show(")); s=s.replace(/pick\(S\[i\]\)/g,'pick(HF[i])');
s+=`const R=show('half ${HALF}',h=>h==='${HALF}'); fs.writeFileSync('${OUT}',R.map(r=>r.map(x=>typeof x==='number'?+x.toFixed(5):x).join(',')).join('\\n')+'\\n')`;
fs.writeFileSync('/home/claude/sim/test/_t135_'+HALF+'.js',"const HF=globalThis.HF||null;\n".slice(0,0)+s); eval.call(null,'0'); const M=require('module'), m=new M('/home/claude/sim/test/_t135_run.js',module); m.filename='/home/claude/sim/test/_t135_run.js'; m.paths=module.paths; m._compile(s,m.filename); fs.unlinkSync('/home/claude/sim/test/_t135_'+HALF+'.js');
