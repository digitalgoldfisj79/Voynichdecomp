const [stage,num]=process.argv.slice(2),i=+num
if(stage==='init')put('scratch/bmenu.json',recipes)
if(stage==='dev'){
 let out=[]
 for(let j=0;j<4;j++){
  let r=run(dev,recipes[i],92300+j,true,'scratch/btrain'+i+'_'+j+'.json')
  let hist=trace.map(p=>JSON.stringify(p))
  if(i===0)put('scratch/bhist'+j+'.json',hist)
  else assert.deepStrictEqual(hist,read('scratch/bhist'+j+'.json'))
  out.push(r)
 }
 put('scratch/bdev'+i+'.json',out)
}
