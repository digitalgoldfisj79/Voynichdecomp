// T130: run build11 (baseline settings) on every half-0 page of the nine sections, 5 seeds, and log every throw by its place, so a second scribe can be fed the same dice.
const fs=require('fs'), W='/home/claude/fresh_20261223/work/'; eval(fs.readFileSync('/home/claude/sim/build11/engine.js','utf8')+';globalThis.E={scribe,readBack,rng,ALLRULES}');
const SEC=['herbalA','herbalB','astro','text','zodiac','baths','rosettes','pharma','stars'], S=JSON.parse(fs.readFileSync('/home/claude/voynichdecomp/research/two_layer_20261225/baseline_v1/settings.json','utf8'));
const RU={...E.ALLRULES,...S.rules}, OUT=[];
for(const s of SEC){ const d=JSON.parse(fs.readFileSync(W+`t122_${s}_R4.json`)), h=d.halves[0], fr={}, ft={}; for(const r of ["para","line","y","other"]){ ft[r]=h.ft[r]||h.ft.other; for(const k of "aeoy") fr[r+"|"+k]=(h.fronts[r+"|"+k]||h.fronts["other|"+k]||h.fronts["y|"+k]).map(x=>x||"-") }
  const T={ft,fr,bare:h.bare,fill:h.fillers,strip:h.strip};
  h.pages.forEach(([f,g,ls],pi)=>{ for(let seed=0;seed<5;seed++){
    const R=E.rng(13000+seed*1000+pi), need=ls.reduce((a,l)=>a+l[1],0), ids=d.seq[g], q=ids[R()*ids.length|0], a=R()*Math.max(1,q.length-need)|0, nt=q.slice(a,a+need).map(c=>T.strip[c]);
    const g2=E.scribe(T,ls,nt,RU), th=[], cl=[], cnt={}, jl={}; let at=null, r=g2.next(), v;
    while(!r.done){ v=r.value;
      if(v.ask==='throw'){ let key; if(v.step==='own') key=['own',v.i]; else if(v.step==='ownf'){ cnt[v.kind]=(cnt[v.kind]||0); key=['ownf',v.kind,cnt[v.kind]++] } else if(v.step==='what'){ jl[v.line]=(jl[v.line]??-1)+1; at=[v.line,jl[v.line]]; key=['what',...at] } else if(v.step==='front'||v.step==='bare') key=['second',...at]; else key=['third',...at];
        const t=[1+(R()*6|0),1+(R()*6|0)]; th.push([key,t]); r=g2.next(t) }
      else if(v.ask==='close'){ const y=R()<2/3; cl.push([at,y]); r=g2.next(y) } else r=g2.next() }
    const out=r.value.out, back=E.readBack(T,out,RU).map(x=>x.e);
    OUT.push({sec:s,folio:f,seed,lines:ls,notes:nt,used:r.value.used,throws:th,closes:cl,out,back}) } }) }
fs.writeFileSync('/home/claude/fresh_20261223/work/t130_engine_log.json',JSON.stringify(OUT)); console.log(OUT.length,'pages logged,',OUT.reduce((a,p)=>a+p.out.flat().length,0),'vords');
