// These functions are evaluated with the frozen trial harness, leaving the writer untouched.
const prior=adjust
const eligible=f=>f!=='-' && ['aiin','ey','ol','y'].every(e=>E.reader(f+e)[0]===f.length && E.reader(f+e)[1]===e)
function signature(f){
 let h=E.glyphs(f)[0]
 return [G(f),/ckh|cth|cph|cfh|ch|sh|k|t|p|f/.test(f),/^(ckh|cth|cph|cfh|ch|sh|k|t|p|f)/.test(f),['qdktpf','a'].map(z=>+(h.length===1&&z.includes(h))).join('')].join('_')
}
function patch(t,avail,c){
 if(c.arm==='ref')return t
 if(c.arm==='first')return prior(t,avail,read('branch/lock.json'))
 if(c.sham){
  const intended=patch(t,avail,{...c,sham:false}),res=structuredClone(t.fr),R=E.rng(845123)
  const pool=Object.keys(res).filter(a=>/^(y|other)\|/.test(a)&&a in avail)
  for(let key of pool){
   let count=res[key].filter((f,j)=>f!==intended.fr[key][j]).length
   const opts=[...new Set(pool.filter(a=>c.wide||a.at(-1)===key.at(-1)).flatMap(a=>res0(a)).filter(eligible))]
   function res0(a){return t.fr[a]}
   let mix=t.fr[key].map((f,j)=>({j,tie:R(),alts:eligible(f)?opts.filter(x=>f!==x&&signature(f)===signature(x)):[]})).filter(u=>u.alts.length)
   assert(mix.length>=count)
   for(let u of mix.sort((a,b)=>a.tie-b.tie).slice(0,count))res[key][u.j]=u.alts[R()*u.alts.length|0]
  }
  return {...t,fr:res}
 }
 let fr=structuredClone(t.fr)
 let rng=E.rng(23971)
 const family=['y','other'].flatMap(r=>Array.from('aeoy',k=>r+'|'+k)).filter(k=>k in avail)
 const inventory=family.flatMap(k=>t.fr[k]).filter(eligible)
 for(let key of family){
  let [r,k]=key.split('|'),d=r==='y'?1:-1
  const same=family.filter(a=>a.endsWith('|'+k)).flatMap(a=>t.fr[a]).filter(eligible)
  const options=[...new Set(c.wide?inventory:same)]
  function preference(f){
   let w=f+k
   let value=0
   if(/^ot/.test(w))value+=1
   if(/^ok/.test(w))value+=.6
   if(/^q/.test(w))value-=1
   if(/^sh/.test(w))value-=1
   if(/^ch/.test(w))value-=.7
   if(/^k/.test(w))value-=.9
   if(/^l/.test(w))value-=.6
   if(/^or/.test(w))value+=.6
   if(/^ol/.test(w))value-=.15
   let pen=/^(ckh|cth|cph|cfh)/.test(w)?1:0
   return d*(c.a*value+c.b*f.length)+c.o*(/^ch/.test(w)?1:0)*d-c.rare*pen
  }
  let changes=[]
  t.fr[key].forEach((f,j)=>{
   if(!eligible(f))return
   let alts=options.filter(x=>x!==f&&signature(f)===signature(x))
   if(!alts.length)return
   let alt=alts.map(x=>({x,v:preference(x)-preference(f),tie:rng()})).sort((a,b)=>b.v-a.v||b.tie-a.tie)[0]
   if(alt.v>1e-6)changes.push({...alt,j,alts})
  })
  changes.sort((a,b)=>b.v-a.v||b.tie-a.tie)
  if(c.extra){
   let used=new Set(changes.slice(0,c.cap).map(a=>a.j))
   let add=[]
   function prefix(f){let w=f+k;return pairs.slice(0,17).map(([x,y])=>Number(w.startsWith(y))).join('')}
   t.fr[key].forEach((f,j)=>{
    if(!eligible(f)||used.has(j))return
    let alts=options.filter(x=>x!==f&&signature(f)===signature(x)&&prefix(x)===prefix(f)&&d*(x.length-f.length)>0)
    if(!alts.length)return
    let alt=alts.map(x=>({x,v:d*(x.length-f.length),tie:rng()})).sort((a,b)=>b.v-a.v||b.tie-a.tie)[0]
    add.push({...alt,j,alts})
   })
   add.sort((a,b)=>b.v-a.v||b.tie-a.tie)
   for(let u of add.slice(0,c.extra))fr[key][u.j]=u.x
  }
  for(let u of changes.slice(0,c.cap))fr[key][u.j]=u.x
 }
 return {...t,fr}
}
const menu=[{arm:'ref'},{arm:'first'}]
for(let wide of [false,true])for(let cap of [1,2,4])for(let [a,b,o,rare] of [[1,0,0,0],[0,1,0,0],[1,.55,.75,0],[1,1.1,.5,.25],[1,1.6,0,.6],[1,1,0,0],[1,.6,0,.25],[1,2,1,0]])menu.push({wide,cap,a,b,o,rare})
for(let i of [28,29,30,31,33,37,39,41])for(let extra of [2,5])menu.push({...menu[i],extra})
adjust=patch
