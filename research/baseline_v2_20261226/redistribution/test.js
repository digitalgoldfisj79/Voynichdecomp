// Instrument the frozen generator through the previous harness.
const fs=require('fs'),rd=f=>fs.readFileSync(f,'utf8')
const src=rd('pairs/run.js').replace("fs.readFileSync('pairs/stages.js','utf8')","(rd('balance/table.js')+'\\n'+rd('balance/audit.js'))")
.replace("eval(src+", "eval(src.replace('trace.push([])','let tally=observer(p,t);trace.push([])').replace('let q=r.value','let q=r.value;tally(q)')+")
eval(src)
