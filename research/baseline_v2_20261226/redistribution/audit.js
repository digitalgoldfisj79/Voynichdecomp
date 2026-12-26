let traffic,usage
function observer(p,t){
 const own={},key=p.s+'_'+p.k,h=usage[key]??={all:{},visible:{}}
 let exposure=traffic.get(p.t)
 if(!exposure){exposure={};traffic.set(p.t,exposure)}
 let prev=[]
 function block(id){if(id)exposure[id]=-1}
 return q=>{
  if(q.say==='ownf')own[q.kind]='other|'+q.kind+'#'+q.cell
  if(q.say!=='vord')return
  if(q.i===0)prev=[]
  let id=q.how==='own'?own[q.kind]:q.col>=0&&q.kind?q.row+'|'+q.kind+'#'+q.col:null
  if(id){
   let [k,j]=id.split('#')
   assert.strictEqual(word(t.fr[k][j]),q.front)
   if(exposure[id]!==-1)exposure[id]=(exposure[id]||0)+1
  }
  if(q.how==='same')prev.forEach(block)
  if(q.closed)block(id)
  prev=q.closed?[...prev,id]:[id]
  for(let v of q.closed?[h.all]:[h.all,h.visible])v[q.front||'-']=(v[q.front||'-']||0)+1
 }
}
const [stage,j]=process.argv.slice(2),i=+j,c=read('balance/lock.json')
function differences(a,b){
 let out={}
 for(let kind of ['visible','all']){
  let n=0,d=0,x={},y={}
  for(let k of Object.keys(a)){
   let r=a[k][kind],s=b[k][kind]
   for(let f of new Set([...Object.keys(r),...Object.keys(s)])){
    let u=r[f]||0,v=s[f]||0
    n+=u;d+=Math.abs(u-v);x[f]=(x[f]||0)+u;y[f]=(y[f]||0)+v
   }
  }
  out[kind]={per_sheet:d/2,pooled:Object.keys(x).reduce((s,f)=>s+Math.abs(x[f]-y[f]),0)/2,n}
 }
 return out
}
if(stage==='export'){
 let out={}
 for(let s of sections)out[s]=tables[s].halves.map(h=>{let fr=exchange(h.t,h.fronts,c).fr;return Object.fromEntries(Object.entries(fr).filter(([k,v])=>JSON.stringify(v)!==JSON.stringify(h.t.fr[k])))})
 put('balance/rows.json',out)
}else{
 let sc=stage==='resB'?reserve:pages,seed=i+({newB:94100,repB:83100,resB:95100})[stage],arms={ref:recipes[0],first:recipes[1],next:c}
 if(stage==='newB')Object.assign(arms,{sham:{...c,random:true},oracle:{...c,oracle:true},from53:{...c,use53:true}})
 let z={},log={},events,counts
 for(let [arm,card] of Object.entries(arms)){
  traffic=new Map();usage={}
  let dest=stage==='resB'||(arm!=='next'&&arm!=='oracle'&&arm!=='from53'&&arm!=='sham')?null:'scratch/'+stage+arm+i+'.json'
  z[arm]=run(sc,card,seed,true,dest)
  if(arm==='ref'){events=trace.map(p=>JSON.stringify(p));counts=usage;info=traffic}
  let unmatched=trace.filter((p,j)=>JSON.stringify(p)!==events[j]).length
  let d=differences(counts,usage)
  log[arm]={unmatched,pages:trace.length,steps:trace.reduce((s,p)=>s+p.length,0),...d,usage}
  if(arm==='oracle'){assert(!d.visible.per_sheet&&!d.all.per_sheet)}
  assert.strictEqual(unmatched,0)
 }
 put('scratch/'+stage+i+'.json',z)
 put('scratch/log'+stage+i+'.json',log)
}
