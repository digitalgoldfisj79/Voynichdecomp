// Run at the root of the unmodified nine-section audit. No changes to build11.
const fs=require('fs'),rd=f=>fs.readFileSync(f,'utf8'),read=f=>JSON.parse(rd(f)),assert=require('assert');
eval(rd('sim/build11/engine.js')+';globalThis.E={rng,runPage,scribe,readBack,glyphs,reader}');
const {sections,rules}=read('baseline_v1/settings.json'),layout=read('data/layout.json'),tables={},reserve=[];
const ok=w=>/^[a-wyz]+$/.test(w);
for(let s of sections){
 const d=tables[s]=read('work/t122_'+s+'_R4.json')
 for(let h of d.halves){
  const fr={},ft={}
  for(let a of ['para','line','y','other','last']){
   ft[a]=h.ft[a]||h.ft.other;
   for(let k of 'aeoy') fr[a+'|'+k]=(h.fronts[a+'|'+k]||h.fronts['other|'+k]||h.fronts['y|'+k]).map(x=>x||'-')
  }
  h.t={ft,fr,fill:h.fillers,strip:h.strip,bare:h.bare}
 }
 if(fs.existsSync('work/t122hold_'+s+'.json')){
  let t=read('work/t122hold_'+s+'.json')
  for(const [folio,ls] of t.written)reserve.push({s,folio,k:2,t,ids:t.seq,ls:ls.map(([p,w])=>[p,w.length]),pg:ls.map(l=>l[1]),avail:t.fr})
 }
}
const pages=[];
for(const s of sections)tables[s].halves.forEach((h,k)=>{
 for(const [folio,g,ls,tx] of h.pages){
 const pg=tx.map(l=>l.split(' '));assert.deepStrictEqual(pg,layout[pages.length].pg)
 pages.push({s,k,folio,t:h.t,ids:tables[s].seq[g],pg,ls,avail:h.fronts})
 }})
const G=w=>E.glyphs(w).length,word=x=>x==='-'?'':x;
function adjust(t,avail,c){
 let fr=structuredClone(t.fr)
 if(!c.n)return t
 let rand=E.rng(20261226)
 for(let k of 'aeoy'){
  let keys=['y|'+k,'other|'+k];if(!keys.every(a=>a in avail))continue
  let [y,o]=keys.map(a=>fr[a])
  const strength=x=>{
   let a=word(x),w=a+k;
   let length=G(a)+.25*a.length
   let pair=/^(qok|qot)/.test(w)?3:/^sh/.test(w)?-2:/^(ol|or|ch)/.test(w)?-1:/^o[kt]/.test(w)?1:0
   return c.l*length+c.p*pair
  }
  function order(row,dir){return row.map((x,i)=>[i,strength(x)]).sort((a,b)=>(a[1]-b[1])*dir||b[0]-a[0])}
  let lo=order(y,1),hi=order(o,-1)
  for(let j=0;j<c.n;j++){
   let [a,u]=lo[j],[b,v]=hi[j];if(v<=u)break
   if(c.sham){a=rand()*18|0;b=rand()*18|0}
   let old=y[a];y[a]=o[b];o[b]=old
  }
  // Concentrate inside a row by copying its modal front into long, rare slots.
  for(let row of [y,o]){
   let count=new Map();for(let x of row)count.set(x,1+(count.get(x)||0))
   let mode=[...count].sort((a,b)=>b[1]-a[1])[0][0]
   let idx=row.map((x,i)=>i).filter(i=>row[i]!==mode&&G(word(row[i]))>=G(word(mode)))
   idx.sort((i,j)=>count.get(row[i])-count.get(row[j])||G(word(row[j]))-G(word(row[i]))||j-i)
   for(let i of idx.slice(0,c.m))row[i]=mode
  }
 }
 return {...t,fr}
}
const configs=[{n:0,l:0,p:0,m:0}]
for(let [l,p] of [[1,0],[1,1],[1,3],[0,1]])for(let n of [1,2,3,4])for(let m of [0,1,2])configs.push({n,l,p,m})
const rulesrc=rd('src/t124_rules.js'),pairs=['DOWN','UP'].flatMap(k=>rulesrc.match(new RegExp(k+'=(\\[[^\\]]+\\])'))[1].replaceAll("'","").slice(1,-1).split(',').map(s=>s.split('|')))
const cache=new Map()
function attrs(w){
 if(!cache.has(w)){
  let a=[],b=[];pairs.forEach(([x,y],j)=>{if(w.endsWith(x))a.push(j);if(w.startsWith(y))b.push(j)})
  cache.set(w,[G(w),a,b])
 }
 return cache.get(w)
}
function stats(P){
 let obs=Array(40).fill(0),exp=obs.slice(),n=0,g=0,c=0,gg=0,cc=0,cg=0,lag=0,clag=0,last='',lastg=0,fg,fc,uniq=new Set(),rep=0
 let ca=obs.slice(),cb=obs.slice(),twin=obs.slice()
 for(const pg of P)for(let l of pg){
  l=l.filter(ok);ca.fill(0);cb.fill(0);twin.fill(0)
  let prev=[]
  for(let w of l){
   let [h,a,b]=attrs(w)
   if(!n){fg=h;fc=w.length}
   for(let j of a)ca[j]++
   for(let j of b){cb[j]++;if(a.includes(j))twin[j]++;if(prev.includes(j))obs[j]++}
   prev=a;n++;g+=h;c+=w.length;gg+=h*h;cc+=w.length*w.length;lag+=h*lastg;clag+=w.length*last.length;rep+=Number(w===last);uniq.add(w);last=w;lastg=h
  }
  if(l.length)for(let i=0;i<40;i++)exp[i]+=(ca[i]*cb[i]-twin[i])/l.length
 }
 const cor=(l,x,xx,f,z)=>(l-(n+1)*(x/n)**2+(f+z)*x/n)/(xx-x*x/n)*n/(n-1)
 const total=(a,k)=>a.slice(...k).reduce((x,y)=>x+y,0),ratio=k=>total(obs,k)/total(exp,k)
 return {n,g,c,glyph:cor(lag,g,gg,fg,lastg),eva:cor(clag,c,cc,fc,last.length),avoid:ratio([0,17]),seek:ratio([17]),types:uniq.size/n,repeat:rep/n,obs,exp}
}
function page(t,p,nt,R,sync,ct){
 let rr=sync?E.rng(R()*4294967296>>>0):R
 // All optional events have their own addresses. No spill-over to the next source start.
 let pos=-1,occ=0,idx=0,cells={},base=sync?Math.floor(rr()*4294967296):0
 let g=E.scribe(t,p.ls,nt,rules),r=g.next()
 while(!r.done){
  let q=r.value
  if(!q.ask){
   if(q.say==='vord'){ct.attempts++;ct.joined+=+q.closed;ct.bare+=+(q.how==='bare');ct.second+=+(q.C!==undefined)}
   if(q.say==='what'){ct.table+=+(q.why==='table');ct.above+=+(q.why==='above')}
   r=g.next();continue
  }
  let step=q.step||'close'
  if(step==='what'){
   let z=q.line*256+q.i
   occ=pos===z?occ+1:0;pos=z
  }
  let h=rr
  if(sync&&pos>=0){
   let kind=['what','bare','front','again','join','close'].indexOf(step);assert(kind>=0)
   h=E.rng((base+Math.imul((pos*16+occ)*8+kind,0x9e3779b1))>>>0)
  }
  if(q.ask==='throw'){ct.dice++;r=g.next([1+(h()*6|0),1+(h()*6|0)])}
  else{ct.close++;r=g.next(h()<2/3)}
 }
 let b=E.readBack(t,r.value.out,rules)
 assert(b.length===r.value.used&&b.every((x,i)=>x.e===nt[i]))
 ct.notes+=r.value.used
 return r.value.out
}
const dev=pages.filter(p=>!p.k),ct0=()=>({notes:0,dice:0,close:0,attempts:0,joined:0,bare:0,second:0,table:0,above:0})
function run(ss,c,seed,sync,savebook){
 let R=E.rng(seed),X=[],cc=[],existing=new Map()
 for(let p of ss){
  if(!existing.has(p.t))existing.set(p.t,adjust(p.t,p.avail,c))
  let T=existing.get(p.t),need=p.ls.reduce((a,b)=>a+b[1],0),q=p.ids[R()*p.ids.length|0],a=R()*Math.max(1,q.length-need)|0,nt=q.slice(a,a+need).map(i=>T.strip[i]),ct=ct0()
  X.push(page(T,p,nt,R,sync,ct));cc.push(ct)
 }
 if(savebook)put(savebook,X)
 return summary(ss,X,cc)
}
function summary(ss,X,cc){
 let scopes={all:ss.map((p,i)=>i)}
 for(let i=0;i<ss.length;i++){
  let p=ss[i];(scopes[p.s]??=[]).push(i)
  if(p.k===1)(scopes.half1??=[]).push(i)
 }
 const result={}
 for(let [k,ix] of Object.entries(scopes)){
  let ct=ct0()
  if(cc)for(let i of ix)for(let z in ct)ct[z]+=cc[i][z]
  result[k]={...stats(ix.map(i=>X[i])),...ct}
 }
 return result
}
function put(f,x){fs.writeFileSync(f+'.tmp',JSON.stringify(x));fs.renameSync(f+'.tmp',f)}
let [stage,j]=process.argv.slice(2);j=+j
if(stage==='init'){
 put('scratch/recipes.json',configs)
 for(let [a,s] of Object.entries({dev,full:pages,reserve}))put('scratch/ms_'+a+'.json',summary(s,s.map(p=>p.pg)))
}
if(stage==='dev')put('scratch/design'+j+'.json',Array.from({length:6},(_,i)=>run(dev,configs[j],52100+i,true)))
if(stage==='full'||stage==='sync'||stage==='reserve'){
 let c=read('branch/lock.json'),res={},sc=stage==='reserve'?reserve:pages
 for(let [k,v] of Object.entries({old:configs[0],v2:c,length:{...c,p:0},sham:{...c,sham:true},boundary:{...c,l:0}})){
  if(stage!=='sync'&&k!=='old'&&k!=='v2')continue
  let dest=stage==='full'||(stage==='sync'&&['old','v2'].includes(k))?'scratch/'+stage+k+j+'.json':null
  res[k]=run(sc,v,(stage==='full'?4000:stage==='sync'?67100:69100)+j,stage!=='full',dest)
 }
 put('scratch/'+stage+j+'.json',res)
}
if(stage==='export'){
 let c=read('branch/lock.json'),patch={}
 for(let s of sections)patch[s]=tables[s].halves.map(h=>{
  let fr=adjust(h.t,h.fronts,c).fr,diff={}
  for(let k in h.t.fr)if(JSON.stringify(fr[k])!==JSON.stringify(h.t.fr[k]))diff[k]=fr[k]
  return diff
 })
 put('branch/printed_rows.json',patch)
}
