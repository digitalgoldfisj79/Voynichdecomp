const fs=require('fs')
const src=fs.readFileSync('branch/trial.js','utf8').split('let [stage,j]')[0]
.replace('let rr=sync?', 'trace.push([]);let steps=trace.at(-1);let rr=sync?')
.replace("if(!q.ask){","if(q.ask)steps.push(q.step||'close');else if(q.say==='vord')steps.push([q.line,q.i,G(q.part),G(q.w),q.e,q.note,q.closed]);if(!q.ask){")
.replace('let R=E.rng(seed)','trace=[];let R=E.rng(seed)')
eval(src+'\nlet trace;\n'+fs.readFileSync('pairs/cards.js','utf8')+'\n'+fs.readFileSync('pairs/stages.js','utf8'))
