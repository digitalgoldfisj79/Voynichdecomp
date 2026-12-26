// Supplementary diagnostic, identical use counts with candidate 53 as reference.
const fs=require('fs'),rd=f=>fs.readFileSync(f,'utf8')
let extra=rd('balance/audit.js').split("if(stage==='export')")[0]
extra+=`
 const z={},log={}
 let events,counts
 for(let [arm,card] of Object.entries({first:recipes[1],equal53:{...c,use53:true,oracle:true}})){
  usage={};traffic=new Map()
  z[arm]=run(pages,card,94100+i,true,'scratch/'+arm+'eq'+i+'.json')
  if(arm==='first'){events=trace.map(a=>JSON.stringify(a));counts=usage;info=traffic}
  assert.deepStrictEqual(trace.map(a=>JSON.stringify(a)),events)
  log[arm]=differences(counts,usage)
  assert.strictEqual(log[arm].all.per_sheet,0)
  assert.strictEqual(log[arm].visible.per_sheet,0)
 }
 put('scratch/equal53stat'+i+'.json',{z,log})
`
eval(rd('balance/test.js').slice(rd('balance/test.js').indexOf('const src=')).replace("rd('balance/audit.js')","extra"))
