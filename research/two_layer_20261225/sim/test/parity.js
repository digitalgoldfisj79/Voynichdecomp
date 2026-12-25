const fs=require('fs'); eval(fs.readFileSync('/home/claude/sim/build/engine.js','utf8')+';globalThis.E={scribe,reader,readBack,runPage,five,rng,ALLRULES}');
const X={}; for(const s of ['herbalB','herbalA','pharma','stars','bathing','sky']) X[s]=JSON.parse(fs.readFileSync(`/home/claude/sim/build/sec_${s}.json`));
const tab=t=>({strip:t.strip,fill:t.fillers,bare:t.bare,ft:t.ft,fr:Object.fromEntries(Object.entries(t.fronts).map(([k,v])=>[k,v.map(x=>x||'-')]))});
const C=JSON.parse(fs.readFileSync('/home/claude/sim/test/cases.json')); let n=0,bad=0,badback=0,bn=0,leftD=0,extra=0,first2=0,three=0;
for(const c of C){ const T=tab(X[c.s].halves[c.h]); let d=0,k=0; const g=E.scribe(T,c.ls,c.notes,{...E.ALLRULES,loose:1}); let r=g.next(); let prevClosed=false; const pend=[];
  while(!r.done){ const v=r.value; if(v.ask==='throw') r=g.next(c.D[d++]); else if(v.ask==='close') r=g.next(nextClose()); else { if(v.say==='vord'){ if(v.closed){ if(v.i===1&&c.ls[v.line][0]) first2++; if(prevClosed) three++ } prevClosed=v.closed } r=g.next() } }
  function nextClose(){ return c.C[k++] }
  const o=r.value.out; o.forEach((l,y)=>l.forEach((w,i)=>{ n++; if(w!==c.out[y][i]) bad++ })); if(d!==c.D.length) leftD++; const b=E.readBack(T,o).map(x=>x.e); bn+=c.back.length; b.forEach((e,i)=>{ if(e!==c.back[i]) badback++ }); if(b.length!==c.back.length) badback++;
}
console.log('vords',n,'different',bad,'| pages with throws left over',leftD,'| notes read back',bn,'different',badback,'| closed-up first two of a paragraph',first2,'| three together',three);
const F=JSON.parse(fs.readFileSync('/home/claude/sim/build/figures.json')); const S=['herbalA','pharma','herbalB','stars','bathing','sky'];
const P=Object.fromEntries(S.map(s=>[s,JSON.parse(fs.readFileSync(`/home/claude/fresh_20261223/work/t117_${s}.json`))]));
let worst=0; for(const nm of [...S,'all']){ const pg=(nm==='all'?S:[nm]).flatMap(s=>P[s].ms), r=E.five(pg); const df=r.v.map((x,i)=>x-F[nm].ms[i]); worst=Math.max(worst,...df.slice(0,4).map(Math.abs)); if(nm==='all') console.log('manuscript figures, JS minus Python:',df.map(x=>x.toExponential(1)).join(' '),'n',r.n,F[nm].n) } console.log('worst of the four exact figures over seven sets',worst.toExponential(1));
