// T130: feed build11 the dice of each printed passage, by place, and check it writes the same lines.
const fs=require('fs'), W='/home/claude/fresh_20261223/work/'; eval(fs.readFileSync('/home/claude/sim/build11/engine.js','utf8')+';globalThis.E={scribe,readBack,ALLRULES}');
const S=JSON.parse(fs.readFileSync('/home/claude/voynichdecomp/research/two_layer_20261225/baseline_v1/settings.json','utf8')), RU={...E.ALLRULES,...S.rules}, P=JSON.parse(fs.readFileSync(W+'t130_passages.json'));
for(const [s,p] of Object.entries(P)){ const h=JSON.parse(fs.readFileSync(W+`t130_print_${s}.json`)), T={ft:h.ft,fr:h.fronts,bare:h.bare,fill:h.fillers};
  const th=new Map(p.throws.map(([k,v])=>[JSON.stringify(k),v])), cnt={}, jl={}; let at, extra=0;
  const get=k=>{ const v=th.get(JSON.stringify(k)); if(v) return v; extra++; return [1,2] };
  const g=E.scribe(T,p.layout,p.notes,RU); let r=g.next();
  while(!r.done){ const v=r.value; if(v.ask==='throw'){ let key; if(v.step==='own') key=['own',v.i]; else if(v.step==='ownf'){cnt[v.kind]=cnt[v.kind]||0; key=['ownf',v.kind,cnt[v.kind]++]} else if(v.step==='what'){ jl[v.line]=(jl[v.line]??-1)+1; at=[v.line,jl[v.line]]; key=['what',...at] } else if(v.step==='front'||v.step==='bare') key=['second',...at]; else key=['third',...at]; r=g.next(get(key)) }
    else if(v.ask==='close'){ const c=th.get(JSON.stringify(['close',...at])); if(!c) extra+=1000; r=g.next(!!c&&c[0]<=4) } else r=g.next() }
  const out=r.value.out.slice(0,p.out.length), same=JSON.stringify(out)===JSON.stringify(p.out), back=E.readBack(T,out,RU).map(x=>x.e);
  console.log(s.padEnd(9),'same lines',same,'| reads back',JSON.stringify(back)===JSON.stringify(p.notes),'| throws build11 asked that the printed scribe did not',extra) }
