const old53=read('pairs/lock.json')
const recipes=[{arm:'v1'},{arm:'53'}]
for(let cap of [1,2,3,5])for(let cross of [0,.8,3])for(let weight of [.25,.6,1.25,2])
 recipes.push({cap,cross,weight})
for(let cap of [2,4,6])for(let cross of [1.5,6])for(let bias of [.7,1.6])for(let weight of [1,2])recipes.push({cap,cross,weight,bias})
for(let j of [16,17,20,21])for(let extra of [1,3,6])recipes.push({...recipes[j],extra})
function exchange(t,avail,c,counts){
 if(c.arm==='v1')return t
 if(c.arm==='53')return patch(t,avail,old53)
 if(c.use53)t=patch(t,avail,old53)
 const fr=structuredClone(t.fr),rand=E.rng(28745)
 const cells=row=>Array.from('aeoy').flatMap(k=>{
  const key=row+'|'+k
  if(!(key in avail))return []
  return t.fr[key].map((f,j)=>({key,k,j,f,sig:signature(f),id:key+'#'+j})).filter(a=>eligible(a.f))
 })
 const y=cells('y'),o=cells('other')
 // Each exchange retains two printed occurrences. Prefer a length contrast
 // and the direction of pair errors, with a cost for changing ending kind.
 function pref(f,k){
  let w=f+k
  let p=/^ot/.test(w)?1.15:/^ok/.test(w)?.45:/^q/.test(w)?-1:/^sh/.test(w)?-1.15:/^ch/.test(w)?-.42:/^k/.test(w)?-.75:/^l/.test(w)?-.65:/^or/.test(w)?.75:/^ol/.test(w)?-.1:0
  return p+c.weight*f.length
 }
 let options=[]
 for(let a of y)for(let b of o){
  if(a.f===b.f||a.sig!==b.sig||(!c.cross&&a.k!==b.k))continue
  if(counts&&(!counts[a.id]||counts[a.id]!==counts[b.id]||counts[a.id]<0))continue
  let gain=(pref(b.f,a.k)+pref(b.f,b.k)-pref(a.f,a.k)-pref(a.f,b.k))/2
  if(a.k!==b.k)gain-=1/c.cross
  if(c.bias){
   let tilt={a:-.3,e:1,y:.75,o:-1}
   gain+=c.bias*(tilt[a.k]-tilt[b.k])*(b.f.length-a.f.length)
  }
  options.push({a,b,gain,tie:rand()})
 }
 let limit=Infinity
 if(c.random){
  let intended=exchange(t,avail,{...c,random:false})
  limit=y.filter(a=>intended.fr[a.key][a.j]!==a.f).length
  for(let z of options)z.gain=z.tie
 }
 let taken=new Set(),n={},m=0
 for(let {a,b,gain} of options.sort((u,v)=>v.gain-u.gain||v.tie-u.tie)){
  if(gain<=1e-6||m>=limit)break
  if(taken.has(a.id)||taken.has(b.id)||n[a.key]>=c.cap||n[b.key]>=c.cap)continue
  for(let u of [a,b]){taken.add(u.id);n[u.key]=(n[u.key]||0)+1}
  fr[a.key][a.j]=b.f;fr[b.key][b.j]=a.f;m++
 }
 if(c.extra&&!c.random){
  // Additional exchanges only between fronts sharing all 17 tested prefix flags.
  let ab=[...y,...o].filter(a=>!taken.has(a.id))
  function code(a){return pairs.slice(0,17).map(([s,f])=>+(a.f+a.k).startsWith(f)).join('')}
  function value(a){return (a.key.startsWith('y|')?1:-1)+({a:-.3,e:.55,y:.85,o:-.9})[a.k]}
  let add=[]
  for(let a of ab)for(let b of ab){
   if(a.sig!==b.sig||a.f.length>=b.f.length||value(a)<=value(b)||code(a)!==code(b))continue
   if(counts&&(!counts[a.id]||counts[a.id]!==counts[b.id]||counts[a.id]<0))continue
   add.push({a,b,v:(value(a)-value(b))*(b.f.length-a.f.length)})
  }
  let used={}
  for(let {a,b} of add.sort((x,y)=>y.v-x.v)){
   if(taken.has(a.id)||taken.has(b.id)||used[a.key]>=c.extra||used[b.key]>=c.extra)continue
   for(let u of [a,b]){taken.add(u.id);used[u.key]=(used[u.key]||0)+1}
   fr[a.key][a.j]=b.f;fr[b.key][b.j]=a.f
  }
 }
 const bag=d=>Object.keys(d).filter(k=>/^(other|y)\|/.test(k)).flatMap(k=>d[k]).sort()
 assert.deepStrictEqual(bag(t.fr),bag(fr))
 return {...t,fr}
}
let info=new Map()
adjust=(t,a,c)=>exchange(t,a,c,c.oracle?info.get(t):null)
