// Separate, diagnostic only. Activate the original concentration pass with zero exchanges.
const source=require('fs').readFileSync('branch/trial.js','utf8').split('let [stage,j]')[0]
.replace('if(!c.n)return t','if(!c.n&&!c.m)return t')
eval(source+`
let j=Number(process.argv[2]);
put('scratch/control'+j+'.json',run(pages,{n:0,l:0,p:0,m:1},67100+j,true))
`)
