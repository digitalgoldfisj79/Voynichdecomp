const fs=require('fs')
eval(fs.readFileSync('branch/trial.js','utf8').split('let [stage,j]')[0]+`
const i=+process.argv[2],seed=83100+i
let z={}
for(let [arm,c] of Object.entries({ref:configs[0],first:read('branch/lock.json')})) z[arm]=run(pages,c,seed,true,'scratch/'+arm+i+'.json')
put('scratch/ctrl'+i+'.json',z)
`)
