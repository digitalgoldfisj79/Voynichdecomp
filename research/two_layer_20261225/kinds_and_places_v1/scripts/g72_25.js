// T144: Ed's 25 checks, the T125 formula, on any arms. node g72_25.js ARMS.json OUT.csv [n]
const fs=require('fs'); const {rules,mean,sd}=require('/home/claude/sim/test/t124_rules.js'); const T=JSON.parse(fs.readFileSync('/home/claude/sim/test/t121_ms.json'));
const src=fs.readFileSync('/home/claude/sim/test/t125_score.js','utf8'); eval(src.split('\n').filter(l=>/^const (ONE|LINE|held)=/.test(l)).map(l=>l.replace(/^const /,'var ')).join('\n').replace(/, BAN=/,'; var BAN=').replace(/, NIL=/,'; var NIL=').replace(/, NEXT=/,'; var NEXT='));
const A=JSON.parse(fs.readFileSync(process.argv[2])), M=rules(T.pages,T.lay,E.rng(1)), K=Object.keys(M).filter(k=>k[0]!=='_'), V={}; for(const a in A) V[a]=A[a].slice(0,+(process.argv[4]||10)).map((P,i)=>rules(P,T.lay,E.rng(10+i)));
const rows=[['rule','about lines','manuscript',...Object.keys(A).flatMap(a=>[a,'held'])]], n={}, nl={}; for(const a in A){n[a]=0;nl[a]=0}
for(const k of K){ const r=[k.replace(/,/g,';'),LINE.includes(k)?1:0,+M[k].toFixed(3)]; for(const a in A){const v=mean(V[a].map(x=>x[k])),h=held(k,v,M[k]); n[a]+=h; if(!LINE.includes(k)) nl[a]+=h; r.push(+v.toFixed(3),h?1:0)} rows.push(r); console.log(r.join(' | ')) }
console.log('HELD of',K.length,JSON.stringify(n)); console.log('not about lines, of',K.length-LINE.length,JSON.stringify(nl)); fs.writeFileSync(process.argv[3],rows.map(r=>r.join(',')).join('\n')+'\n');
