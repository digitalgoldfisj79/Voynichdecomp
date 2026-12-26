const fs=require('fs')
eval(fs.readFileSync('branch/trial.js','utf8').split('let [stage,j]')[0]+'\n'+fs.readFileSync('pairs/cards.js','utf8')+`
let i=Number(process.argv[2])
for(let [a,c] of Object.entries({baseB:menu[0],priorB:read('pairs/lock.json')}))
 run(pages,c,94100+i,true,'scratch/'+a+i+'.json')
`)
