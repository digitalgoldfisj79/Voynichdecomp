// The scribe, the reader and the five figures. The rules are the ones on page 1 of the hand-trial sheet, nothing more.
const TALL=/ckh|cth|cph|cfh|ch|sh|k|t|p|f/g, GLYPH=/ckh|cth|cph|cfh|ch|sh|./g;
const glyphs=w=>w.match(GLYPH)||[];
// The reader's rule: last bench or tall sign, on to the first a o e y, stop after the first l r n m s y g.
function reader(w){
  let s=0; for(const m of w.matchAll(TALL)) s=m.index+m[0].length;
  const v=w.slice(s).search(/[aoey]/); if(v<0) return [s,'-',''];
  s+=v; const c=w.slice(s).search(/[lrnmsyg]/), end=c<0?w.length:s+c+1; return [s,w.slice(s,end),w.slice(end)];
}
const kindOf=e=>'aey'.includes(e[0])?e[0]:'o';
const ALLRULES={own:1,above:1,ownf:1,same:1,close:1,place:1,end:1,house:1,ends:1,last:0,join:1,bare2:1,wheel:1,back:0,seekq:0,lone:0,loneq:0,open:0,openset:0,nobare:0,ty:0,dyq:0,pclose:2/3,samemax:6};
// The four houses of line openers (Super Grammar, SGT13)
const ROWBY={R12:w=>/dy$/.test(w)?'y':/n$/.test(w)?'n':/y$/.test(w)?'yo':/l$/.test(w)?'l':/[rso]$/.test(w)?'rso':'other',R13:w=>/(dy|n)$/.test(w)?'y':/[lrso]$/.test(w)?'lrso':'other'};
const HOUSE={q:1,t:1,d:2,o:2,ch:3,sh:3,s:4,y:4};
// CONNECT: joins the scribe does not like. last sign of the vord before -> openers that send him back for one more throw
const SHUN={y:'a',n:'alrktpf',l:'a',r:'qdlrktpf',s:'qdktpfs',o:'oCS',d:'ktpf'};
const opener=w=>{ const g=glyphs(w)[0]; return g==='ch'?'C':g==='sh'?'S':g };
const SHORT={y:'a',l:'a',n:'a',r:'qdktpf',s:'qdktpf'};   // the two-line card
const shunned=(p,w,j)=>((j===2?SHORT:SHUN)[p.at(-1)]||'').includes(opener(w));
// One page. A generator: it asks for throws ({ask:'throw'}) and for a yes or no on closing up ({ask:'close'}), and reports each vord.
// lines: [[first line of a paragraph?, number of vords], ...]  notes: list of endings in order
function* scribe(T,lines,notes,rules=ALLRULES,given=null){
  const {ft,fr,bare,fill}=T, cell=(row,k,a,b)=>{const x=fr[row+'|'+k][((a-1)>>1)*6+b-1]; return x==='-'?'':x};
  const own=[], ownf={}, out=[]; let nx=0;
  if(given){ own.push(...given.own); Object.assign(ownf,given.ownf) }
  else{
    for(let i=0;i<3;i++){ const [a,b]=yield {ask:'throw',step:'own',i}; let j=(a%2?0:6)+b-1, e=ft.y[j]; if(e==='-'){ j=ft.y.findIndex(x=>x!=='-'); e=ft.y[j] } own.push(e); yield {say:'own',i,a,b,got:e,cell:j} }
    for(const k of 'aeoy'){ let a,b; do [a,b]=yield {ask:'throw',step:'ownf',kind:k}; while(a+b===7); ownf[k]=cell('other',k,a,b); yield {say:'ownf',kind:k,a,b,got:ownf[k],cell:((a-1)>>1)*6+b-1} }
  }
  yield {say:'ready',own,ownf};
  for(let y=0;y<lines.length;y++){
    const [para,n]=lines[y], up=out[out.length-1], line=[]; let last=null; out.push(line);
    while(line.length<n){
      const i=line.length, end=i===n-1&&n>2, place=i===0&&para?'para':i===0?'line':rules.last&&end?'last':rules.rowby?ROWBY[rules.rowby](line[i-1]):(rules.ty===3?/(dy|n)$/.test(line[i-1]):rules.ty===2?line[i-1].endsWith('dy'):rules.ty?(g=>g.at(-1)==='y'&&!['k','t','p','f'].includes(g.at(-2)))(glyphs(line[i-1])):line[i-1].endsWith('y'))?'y':'other', row=rules.place?place:'other';
      const [a0,b0]=yield {ask:'throw',step:'what',line:y,i,row}; let a=a0, b=b0, e=null, why='', note=-1, at=-1, forced='';
      if(a>=5&&!end&&nx<notes.length){ note=nx++; e=notes[note]; why='note' }
      else{
        if(a>=5){ forced=end?'end':'out'; a=a===5?4:3 }
        if(a===1&&(place==='para'||!rules.own)) a=3; if(a===2&&(place==='para'||!rules.above)) a=4;
        if(a===1){ e=own[(b-1)>>1]; why='own' }
        else{
          if(a===2){ if(up){ const u=reader(up[Math.min(i,up.length-1)])[1]; if(fill.includes(u)){ e=u; why='above' } } a=4 }
          if(e===null){ at=(a===4?0:6)+b-1; e=ft[row][at]; why='table'; if(rules.nobare) while(e==='-'){ at=(at+1)%12; e=ft[row][at] } }
        }
      }
      yield {say:'what',line:y,i,a:a0,b:b0,row,why,e,note,at,forced};
      const [A,Bb]=yield {ask:'throw',step:e==='-'?'bare':'front',line:y,i,row,e};
      const V={say:'vord',line:y,i,a:a0,b:b0,A,B:Bb,row,why,e,note,at,forced,closed:false};
      if(e==='-'){ const w=bare[Bb-1]; line.push(w); last=null; yield Object.assign(V,{w,front:'',end:'',how:'bare',why:'bare',part:w}); continue }
      const k=kindOf(e); let f, how='table', col=((A-1)>>1)*6+Bb-1;
      if(rules.end&&end&&/r$/.test(e)&&Bb<=4) V.e=V.closing=e=e.slice(0,-1)+'m';   // the line's last vord closes in m
      if(A+Bb===7&&(place==='para'||!rules.ownf||rules.ends&&(i===0||end))){ col=((A-1)>>1)*6+6-Bb; f=cell(row,k,A,7-Bb); how='turned' }
      else if(A+Bb===7){ f=ownf[k]; how='own'; col=-1 }
      else f=cell(row,k,A,Bb);
      if(rules.back&&A===Bb&&A===1&&why==='table'&&!V.closing){
        const all=out.flat(), j=[2,3,4,5].map(d=>all[all.length-d]).find(x=>{ if(!x) return false; const [,pe,rest]=reader(x); return !rest&&fill.includes(pe) });
        if(j){ line.push(j); last=[0,reader(j)[1]]; yield Object.assign(V,{w:j,part:j,front:j.slice(0,reader(j)[0]),end:reader(j)[1],how:'back',closed:false}); continue }
      }
      if(A===Bb&&A<=rules.samemax&&i>0&&rules.same){ const p=line[line.length-1], [s,pe]=reader(p); if(pe!=='-'&&p.slice(0,s)+e!==p){ f=p.slice(0,s); how='same'; col=-1 } }
      if(rules.house&&place==='line'&&up&&Bb%2===0){   // not the same house as the vord above: one more throw for the front
        const h=HOUSE[glyphs(f+e)[0]]; if(h&&h===HOUSE[glyphs(up[0])[0]]){ const [C,Db]=yield {ask:'throw',step:'again',line:y,i,row,e}; V.C=C; V.D=Db; V.was=f; if(C+Db===7&&rules.ownf&&!rules.ends){ f=ownf[k]; how='own'; col=-1 } else { const d=C+Db===7?7-Db:Db; f=cell(row,k,C,d); how='table'; col=((C-1)>>1)*6+d-1 } }
      }
      if(rules.wheel&&place==='line'&&up&&how!=='wheel'){   // light die 1: open with what the sign above calls for
        const o=opener(up[0]), odd=Bb%2===1; if(A===1){ const x=o==='q'?(odd?'ch':'sh'):o==='y'?(odd?'d':'ok'):'doCS'.includes(o)?(odd?'qok':'qot'):null; if(x&&!(x==='d'&&/^[eo]/.test(e))){ f=x; how='wheel'; col=-1 } }
        else if(opener(f+e)==='q'&&!'doCSs'.includes(o)&&Bb%2===0&&V.C===undefined){ const [C,Db]=yield {ask:'throw',step:'again',line:y,i,row,e}; V.C=C; V.D=Db; V.was=f; const d=C+Db===7?7-Db:Db; f=cell(row,k,C,d); how='table'; col=((C-1)>>1)*6+d-1 }
      }
      if(i>0){
        const p=line[line.length-1];
        const lone=glyphs(p).length<=2;
        if(rules.lone&&lone&&/[rs]$/.test(p)&&A<=rules.lone){ f=''; how='stands bare'; col=-1 }
        else if(rules.loneq&&glyphs(p).length===1&&'qo'.includes(opener(f+e))){ const [C,Db]=yield {ask:'throw',step:'join',line:y,i,row,e}; V.C=C; V.D=Db; V.was=f; const d=C+Db===7?7-Db:Db; f=cell(row,k,C,d); how='table'; col=((C-1)>>1)*6+d-1 }
        else if(rules.dyq&&(rules.dyq===2?/[de]y$/:/dy$/).test(p)&&f&&f[0]==='o'&&A%2===0&&reader('q'+f+e)[1]===e){ f='q'+f; how='q set before' }
        else if(rules.bare2&&k==='a'&&/[rs]$/.test(p)&&A<=3){ f=''; how='stands bare'; col=-1 }
        else if(rules.join&&shunned(p,f+e,rules.join)){ const [C,Db]=yield {ask:'throw',step:'join',line:y,i,row,e}; V.C=C; V.D=Db; V.was=f; const d=C+Db===7?7-Db:Db; f=cell(row,k,C,d); how='table'; col=((C-1)>>1)*6+d-1 }
      }
      if(i>0&&rules.seekq&&line[line.length-1].endsWith('y')&&/^o[kt]/.test(f+e)&&f&&A%2===0){ f='q'+f; how='q set before' }
      if(rules.open&&!V.closing&&line.length+2<n&&f&&A>=7-rules.open){
        const m=(rules.openset===2?/^(ol(?=ch|sh|[ktpf])|[srly]|o(?=[ktl]))./:rules.openset===1?/^(ol(?=ch|sh|[ktpf])|[srly])./:/^([srly])./).exec(f+e);
        if(m){ const s0=m[1], rest=(f+e).slice(s0.length), ex=reader(rest)[1], e0=reader(s0)[1]; if(ex===e&&(e0==='-'||fill.includes(e0))){ line.push(s0); line.push(rest); last=[note<0?glyphs(rest).length:0,e]; yield Object.assign(V,{w:rest,part:rest,front:(f+e).slice(s0.length,(f+e).length-e.length),end:e,how:'opened',lone:s0,kind:k,closed:false}); continue } }
      }
      const w=f+e; let joined=false;
      if(line.length&&last&&rules.close&&!V.closing){   // a vord closed in m stands alone
        const p=line[line.length-1];
        if(glyphs(p+w).length<=7){
          const m=/^(ckh|cth|cph|cfh|ch|sh|k|t|p|f)/.test(w);
          if(!rules.loose&&(para&&i===1||last[2])) ;   // never the first two vords of a paragraph, never three together
          else if(m){ if(last[0]>0&&last[0]<=4&&'olry'.includes(p.at(-1))&&!(para&&i===1)) joined=yield {ask:'close',pair:p+w} }
          else if(note<0&&glyphs(w).length<=5&&(rules.loose?'oaelr':'lr').includes(last[1].at(-1))){ const [,pe,rest]=reader(p+w), cuts=pe===last[1]&&rest===w; if(cuts||rules.loose) joined=(yield {ask:'close',pair:p+w})&&cuts }
        }
      }
      if(joined){ line[line.length-1]+=w; const q=line[line.length-1]; last=[0,q.slice(reader(q)[0]),1] }
      else{ line.push(w); last=[note<0?glyphs(w).length:0,e] }
      yield Object.assign(V,{w:line[line.length-1],part:w,front:f,end:e,how,col,kind:k,closed:joined});
    }
  }
  return {out,used:nx};
}
// Read a page back: the endings that are notes, in order, with the vord each sits in
function readBack(T,lines,rules=ALLRULES){
  const got=[]; lines.forEach((l,y)=>l.forEach((w,i)=>{ if(rules.end&&l.length>2&&i===l.length-1) return;   // the last vord of a line is always a filler
    let base=0, r=w; for(;;){ const [s,e,rest]=reader(r); if(e!=='-'&&!T.fill.includes(e)) got.push({e,line:y,i,from:base+s,to:base+s+e.length}); if(!rest) break; base+=s+e.length; r=rest } })); return got;
}
// Run a page straight through on a source of throws
function runPage(T,lines,notes,rnd,rules,given){
  const g=scribe(T,lines,notes,rules,given); let r=g.next(), v;
  while(!r.done){ v=r.value; r=v.ask==='throw'?g.next([1+(rnd()*6|0),1+(rnd()*6|0)]):v.ask==='close'?g.next(rnd()<(rules&&rules.pclose!==undefined?rules.pclose:2/3)):g.next() } return r.value;
}
function rng(seed){ let a=seed>>>0; return ()=>{ a=a+0x6D2B79F5|0; let t=Math.imul(a^a>>>15,1|a); t=t+Math.imul(t^t>>>7,61|t)^t; return ((t^t>>>14)>>>0)/4294967296 } }
// The five figures, counted as in T117
function MI(P,A,rnd,R=8){
  const n=P.length, pi=new Map, ai=new Map, p=P.map(x=>pi.get(x)??(pi.set(x,pi.size),pi.size-1)), a=Int32Array.from(A,x=>ai.get(x)??(ai.set(x,ai.size),ai.size-1)), m=ai.size;
  const info=()=>{ const c=new Float64Array(pi.size*m); for(let i=0;i<n;i++) c[p[i]*m+a[i]]++; let h=0; for(const v of c) if(v) h+=v/n*Math.log2(v/n); return h };
  const h=info(); let s=0; for(let r=0;r<R;r++){ for(let i=n-1;i>0;i--){ const j=rnd()*(i+1)|0, t=a[i]; a[i]=a[j]; a[j]=t } s+=info() } return h-s/R;
}
function five(pages,rnd=rng(1)){
  const cnt=xs=>{ const c=new Map; for(const x of xs) c.set(x,(c.get(x)||0)+1); return c }, L=pages.flat().filter(l=>l.length), W=L.flat(), t=W.join(' '), n=t.length;
  const c1=cnt(t), c2=new Map; for(let i=0;i<n-1;i++){ const k=t.charCodeAt(i)*65536+t.charCodeAt(i+1); c2.set(k,(c2.get(k)||0)+1) }
  let H=0; for(const v of c2.values()) H-=v/(n-1)*Math.log2(v/(n-1)); for(const v of c1.values()) H+=v/n*Math.log2(v/n);
  const f=[...cnt(W).values()].sort((a,b)=>b-a).slice(0,1000), lx=f.map((_,i)=>Math.log(i+1)), ly=f.map(Math.log), mean=x=>x.reduce((a,b)=>a+b,0)/x.length, mx=mean(lx), my=mean(ly); let sxy=0, sxx=0; lx.forEach((x,i)=>{ sxy+=(x-mx)*(ly[i]-my); sxx+=(x-mx)*(x-mx) });
  const x=W.map(w=>w.length), xm=mean(x); let num=0, den=0; for(let i=0;i<x.length;i++){ den+=(x[i]-xm)*(x[i]-xm); if(i) num+=(x[i]-xm)*(x[i-1]-xm) }
  const P=[], A=[], Z=[]; for(const l of L) if(l.length>2) l.forEach((w,j)=>{ const g=glyphs(w); P.push(j===0?'f':j===l.length-1?'l':'i'); A.push(g[0]); Z.push(g.at(-1)) });
  let a=0, b=0; for(const pg of pages) for(let i=1;i<pg.length;i++) if(pg[i].length&&pg[i-1].length){ const s=new Set(pg[i-1]); for(const w of pg[i]) a+=s.has(w); b+=pg[i].length }
  return {v:[H,-sxy/sxx,a/b,num/(x.length-1)/(den/x.length),MI(P,A,rnd)+MI(P,Z,rnd)],n:W.length};
}
