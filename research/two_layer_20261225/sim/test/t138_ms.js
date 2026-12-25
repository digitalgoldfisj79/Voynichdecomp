// T138: the manuscript's own 25 figures, 200 shuffles' worth: mean of 40 runs
const fs=require('fs'), {rules}=require('/home/claude/sim/test/t138_rules.js'), M=JSON.parse(fs.readFileSync('/home/claude/sim/test/t121_ms.json')), S={}; for(let i=0;i<40;i++){ const o=rules(M.pages,M.lay,E.rng(70000+i)); for(const k in o) if(k[0]!=='_') (S[k]=S[k]||[]).push(o[k]) }
fs.writeFileSync('/home/claude/fresh_20261223/work/t138/ms.json',JSON.stringify(Object.fromEntries(Object.entries(S).map(([k,v])=>[k,v.reduce((a,b)=>a+b)/v.length])))); console.log(Object.keys(S).length);
