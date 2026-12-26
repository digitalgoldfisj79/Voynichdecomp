const [stage,ii]=process.argv.slice(2),i=Number(ii)
function match(a,b){
 if(a.length!==b.length)return false
 for(let j=0;j<a.length;j++)if(JSON.stringify(a[j])!==JSON.stringify(b[j]))return false
 return true
}
if(stage==='init')put('scratch/menu.json',menu)
if(stage==='train'){
 let z=[]
 for(let j=0;j<5;j++){
  let seed=79100+j
  let r=run(dev,menu[i],seed,true)
  if(i===0)put('scratch/trace'+j+'.json',trace)
  else if(i!==1&&!match(trace,read('scratch/trace'+j+'.json'))){z=[];break}
  z.push(r)
 }
 put('scratch/pfit'+i+'.json',z)
}
if(stage==='export'){
 let c=read('pairs/lock.json'),out={}
 for(let s of sections)out[s]=tables[s].halves.map(h=>{
  let a=patch(h.t,h.fronts,c),d={}
  for(let k of Object.keys(a.fr))if(JSON.stringify(a.fr[k])!==JSON.stringify(h.t.fr[k]))d[k]=a.fr[k]
  return d
 })
 put('pairs/rows.json',out)
}
if(['fresh','repeat','spare'].includes(stage)){
 let c=read('pairs/lock.json'),sc=stage==='spare'?reserve:pages,sync=stage!=='repeat',seed=i+({fresh:83100,repeat:4000,spare:84100})[stage]
 let x={},t0,logs={}
 for(let [arm,card] of Object.entries({ref:menu[0],next:c,sham:{...c,sham:true},first:menu[1]})){
  if(stage==='repeat'&&['first','sham'].includes(arm))continue
  if(stage==='fresh'&&arm==='first'){x.first=read('scratch/ctrl'+i+'.json').first;continue}
  let dest=arm==='next'&&stage!=='spare'?'scratch/'+(sync?'next':'again')+i+'.json':null
  x[arm]=run(sc,card,seed,sync,dest)
  if(arm==='ref'){
   t0=trace
   assert(trace.every(v=>v.length>0))
   if(stage==='fresh')assert.deepStrictEqual(x.ref,read('scratch/ctrl'+i+'.json').ref)
   if(stage==='repeat')assert.deepStrictEqual(x.ref,read('scratch/full'+i+'.json').old)
  }
  if(arm==='next'||arm==='sham'){
   logs[arm]=sc.map((p,j)=>({folio:p.folio,s:p.s,events:t0[j].length,opportunities:t0[j].filter(q=>q==='close').length,exact:match([trace[j]],[t0[j]])}))
  }
 }
 if(stage==='repeat')x.first=read('scratch/full'+i+'.json').v2
 put('scratch/audit'+stage+i+'.json',logs)
 put('scratch/'+stage+i+'.json',x)
}
