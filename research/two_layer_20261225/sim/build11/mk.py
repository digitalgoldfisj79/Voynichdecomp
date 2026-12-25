s=open('/home/claude/sim/build10/engine.js').read()
def r(a,b,n=1):
    global s
    assert s.count(a)==n,(s.count(a),a); s=s.replace(a,b)
r("ends:1,last:0};","ends:1,last:0,join:1,bare2:1,wheel:1,back:0,seekq:0};")
r("// One page. A generator:","""// CONNECT: joins the scribe does not like. last sign of the vord before -> openers that send him back for one more throw
const SHUN={y:'a',n:'alrktpf',l:'a',r:'qdlrktpf',s:'qdktpfs',o:'oCS',d:'ktpf'};
const opener=w=>{ const g=glyphs(w)[0]; return g==='ch'?'C':g==='sh'?'S':g };
const SHORT={y:'a',l:'a',n:'a',r:'qdktpf',s:'qdktpf'};   // the two-line card
const shunned=(p,w,j)=>((j===2?SHORT:SHUN)[p.at(-1)]||'').includes(opener(w));
// One page. A generator:""")
r("      const w=f+e; let joined=false;","""      if(rules.wheel&&place==='line'&&up&&how!=='wheel'){   // light die 1: open with what the sign above calls for
        const o=opener(up[0]), odd=Bb%2===1; if(A===1){ const x=o==='q'?(odd?'ch':'sh'):o==='y'?(odd?'d':'ok'):'doCS'.includes(o)?(odd?'qok':'qot'):null; if(x&&!(x==='d'&&/^[eo]/.test(e))){ f=x; how='wheel'; col=-1 } }
        else if(opener(f+e)==='q'&&!'doCSs'.includes(o)&&Bb%2===0&&V.C===undefined){ const [C,Db]=yield {ask:'throw',step:'again',line:y,i,row,e}; V.C=C; V.D=Db; V.was=f; const d=C+Db===7?7-Db:Db; f=cell(row,k,C,d); how='table'; col=((C-1)>>1)*6+d-1 }
      }
      if(i>0){
        const p=line[line.length-1];
        if(rules.bare2&&k==='a'&&/[rs]$/.test(p)&&A<=3){ f=''; how='stands bare'; col=-1 }
        else if(rules.join&&shunned(p,f+e,rules.join)){ const [C,Db]=yield {ask:'throw',step:'join',line:y,i,row,e}; V.C=C; V.D=Db; V.was=f; const d=C+Db===7?7-Db:Db; f=cell(row,k,C,d); how='table'; col=((C-1)>>1)*6+d-1 }
      }
      if(i>0&&rules.seekq&&line[line.length-1].endsWith('y')&&/^o[kt]/.test(f+e)&&f&&A%2===0){ f='q'+f; how='q set before' }
      const w=f+e; let joined=false;""")
# the vord three, four or five back, whole, on a double one
r("      if(A===Bb&&i>0&&rules.same){","""      if(rules.back&&A===Bb&&A===1&&why==='table'&&!V.closing){
        const all=out.flat(), j=[2,3,4,5].map(d=>all[all.length-d]).find(x=>{ if(!x) return false; const [,pe,rest]=reader(x); return !rest&&fill.includes(pe) });
        if(j){ line.push(j); last=[0,reader(j)[1]]; yield Object.assign(V,{w:j,part:j,front:j.slice(0,reader(j)[0]),end:reader(j)[1],how:'back',closed:false}); continue }
      }
      if(A===Bb&&i>0&&rules.same){""")
open('engine.js','w').write(s)
