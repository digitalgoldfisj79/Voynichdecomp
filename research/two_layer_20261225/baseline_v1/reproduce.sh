#!/bin/bash
# Rebuild the baseline's 20 books from the frozen files and check them against SCORECARD.csv.   bash reproduce.sh EMPTY_FOLDER
set -e; [ -n "$1" ] || { echo "usage: bash reproduce.sh EMPTY_FOLDER"; exit 1; }
H="$(cd "$(dirname "$0")" && pwd)"; bash "$H/../restore.sh" "$1"; R="$(cd "$1" && pwd)"; cd "$R/sim/test"
node t124_books.js 20 S; node t124_rules.js t124_books.json > /dev/null
node -e "const fs=require('fs');eval(fs.readFileSync('$R/sim/build11/engine.js','utf8')+';globalThis.E={five,rng}');const ok=w=>/^[a-wyz]+\$/.test(w),cl=P=>P.map(p=>p.map(l=>l.filter(ok))),m=x=>x.reduce((a,b)=>a+b,0)/x.length,s=x=>Math.sqrt(x.reduce((a,b)=>a+(b-m(x))**2,0)/(x.length-1));const v=JSON.parse(fs.readFileSync('t124_books.json')).S.map((P,i)=>E.five(cl(P),E.rng(i)).v);fs.writeFileSync('$R/five.json',JSON.stringify(v[0].map((_,j)=>[m(v.map(x=>x[j])),s(v.map(x=>x[j]))])))"
python3 "$H/check_baseline.py" "$R"
