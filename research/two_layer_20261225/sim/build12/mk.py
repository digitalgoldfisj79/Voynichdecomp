# build12 = build11 with the spacing rules of T127 as options (all off = build11)
s=open('/home/claude/sim/build11/engine.js').read()
def r(a,b,n=1):
    global s
    assert s.count(a)==n,(s.count(a),a); s=s.replace(a,b)
r("back:0,seekq:0};","back:0,seekq:0,lone:0,loneq:0,open:0,openset:0,nobare:0,ty:0,dyq:0,pclose:2/3,samemax:6};")
# a lone vord = one or two signs. (a) bare after a lone vord in r or s; (b) no q or o after a single lone sign
r("        if(rules.bare2&&k==='a'&&/[rs]$/.test(p)&&A<=3)","        const lone=glyphs(p).length<=2;\n        if(rules.lone&&lone&&/[rs]$/.test(p)&&A<=rules.lone){ f=''; how='stands bare'; col=-1 }\n        else if(rules.loneq&&glyphs(p).length===1&&'qo'.includes(opener(f+e))){ const [C,Db]=yield {ask:'throw',step:'join',line:y,i,row,e}; V.C=C; V.D=Db; V.was=f; const d=C+Db===7?7-Db:Db; f=cell(row,k,C,d); how='table'; col=((C-1)>>1)*6+d-1 }\n        else if(rules.bare2&&k==='a'&&/[rs]$/.test(p)&&A<=3)")
r("if(A===Bb&&i>0&&rules.same){","if(A===Bb&&A<=rules.samemax&&i>0&&rules.same){")
# (e) opening up: s r l y (or ol before a bench or tall sign) at the head of a vord stands apart. never at the line's end
r("      const w=f+e; let joined=false;","""      if(rules.open&&!V.closing&&line.length+2<n&&f&&A>=7-rules.open){
        const m=(rules.openset===2?/^(ol(?=ch|sh|[ktpf])|[srly]|o(?=[ktl]))./:rules.openset===1?/^(ol(?=ch|sh|[ktpf])|[srly])./:/^([srly])./).exec(f+e);
        if(m){ const s0=m[1], rest=(f+e).slice(s0.length), ex=reader(rest)[1], e0=reader(s0)[1]; if(ex===e&&(e0==='-'||fill.includes(e0))){ line.push(s0); line.push(rest); last=[note<0?glyphs(rest).length:0,e]; yield Object.assign(V,{w:rest,part:rest,front:(f+e).slice(s0.length,(f+e).length-e.length),end:e,how:'opened',lone:s0,kind:k,closed:false}); continue } }
      }
      const w=f+e; let joined=false;""")
# no list of lone signs: a dash means take the line below
r("          if(e===null){ at=(a===4?0:6)+b-1; e=ft[row][at]; why='table' }","          if(e===null){ at=(a===4?0:6)+b-1; e=ft[row][at]; why='table'; if(rules.nobare) while(e==='-'){ at=(at+1)%12; e=ft[row][at] } }")
s=s.replace("rnd()<2/3","rnd()<(rules&&rules.pclose!==undefined?rules.pclose:2/3)")
r("line[i-1].endsWith('y')?'y':'other'","(rules.ty===3?/(dy|n)$/.test(line[i-1]):rules.ty===2?line[i-1].endsWith('dy'):rules.ty?(g=>g.at(-1)==='y'&&!['k','t','p','f'].includes(g.at(-2)))(glyphs(line[i-1])):line[i-1].endsWith('y'))?'y':'other'")
A_="        else if(rules.bare2&&k==='a'&&/[rs]$/.test(p)&&A<=3)"
assert s.count(A_)==1
s=s.replace(A_,"        else if(rules.dyq&&(rules.dyq===2?/[de]y$/:/dy$/).test(p)&&f&&f[0]==='o'&&A%2===0&&reader('q'+f+e)[1]===e){ f='q'+f; how='q set before' }\n"+A_)
r("rules.last&&end?'last':","rules.last&&end?'last':rules.rowby?ROWBY[rules.rowby](line[i-1]):")
r("const HOUSE={","const ROWBY={R12:w=>/dy$/.test(w)?'y':/n$/.test(w)?'n':/y$/.test(w)?'yo':/l$/.test(w)?'l':/[rso]$/.test(w)?'rso':'other',R13:w=>/(dy|n)$/.test(w)?'y':/[lrso]$/.test(w)?'lrso':'other'};\nconst HOUSE={")
open('/home/claude/sim/build12/engine.js','w').write(s)
