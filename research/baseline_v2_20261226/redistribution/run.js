const fs=require('fs'),rd=f=>fs.readFileSync(f,'utf8')
let src=rd('pairs/run.js').replace("fs.readFileSync('pairs/stages.js','utf8')","(rd('balance/table.js')+'\\n'+rd('balance/stage.js'))")
eval(src)
