// T124: the missing rules, one at a time. node t124_books.js N  -> t124_books.json
const fs=require('fs'); let s=fs.readFileSync('/home/claude/sim/test/t122.js','utf8').replace('build10/engine.js','build11/engine.js').replace('+process.argv[2]||20','+process.argv[2]||10'); s=s.slice(0,s.indexOf('const RP=[]')); s=s.slice(0,s.indexOf("console.log(' '.repeat(38)"));
s=s.replace('`t122_${s}_${t}.json`',"(t==='ONE'||t==='TWO'?`t134_${t}_${s}.json`:`t122_${s}_${t}.json`)").replace("R5:load('R5')","R5:load('R5'),ONE:load('ONE'),TWO:load('TWO')");
eval(s+`;const RP=[],RY=[]; for(const s of SEC) for(const h of TB.R0[s].halves) for(const [f,g,ls,tx] of h.pages){ RP.push(tx.map(l=>l.split(' '))); RY.push(ls) }
const all=fs.readFileSync('/home/claude/sim/test/t122.js','utf8'), b=all.slice(all.indexOf('function bag('),all.indexOf('\\n',all.indexOf('function bag('))); eval(b+';globalThis.bag=bag');
const off={seekq:0,join:0,bare2:0,wheel:0,back:0,house:1,end:1,ends:1,last:0}, V={D:{},J:{join:1},Jb:{join:1,bare2:1},W:{wheel:1},R:{back:1},All:{join:1,bare2:1,wheel:1,back:1},F:{join:1,bare2:1,wheel:1,seekq:1},G:{join:1,bare2:1,wheel:1},S:{join:2,bare2:1,wheel:1},ONE:{join:2,bare2:1,wheel:1},TWO:{join:2,bare2:1,wheel:1}}, B={};
const names=(process.argv[3]||Object.keys(V).join()).split(','); B.byplace=[]; for(let i=0;i<N;i++) B.byplace.push(bag(E.rng(500+i),1)[0]);
for(const n of names){ const chk={n:0,bad:0}; B[n]=[]; for(let i=0;i<N;i++) B[n].push(book(TB[n]||TB.R4,E.rng(4000+i),{...E.ALLRULES,...off,...V[n]},chk)[0]); console.log(n,chk.n,'notes,',chk.bad,'sides read back wrong') }
fs.writeFileSync('/home/claude/fresh_20261223/work/t134_books.json',JSON.stringify(B))`);
