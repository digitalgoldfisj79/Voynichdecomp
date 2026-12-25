import re, subprocess
b='/home/claude/fresh_20261223/'; H=open(b+'handtrial/project/Main.dc.html').read(); hel=re.search(r'<helmet>(.*?)</helmet>',H,re.S).group(1); body=re.search(r'</helmet>(.*?)</x-dc>',H,re.S).group(1)
open(b+'work/t67_print.html','w').write('<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Two tables, two dice: hand trial</title>'+hel+'<style>@page{size:A4;margin:0}html,body{height:1122px;overflow:hidden;-webkit-print-color-adjust:exact;print-color-adjust:exact}</style></head><body>'+body+'<script>var r=document.body.firstElementChild,b=0;[...r.children].forEach(function(c){b=Math.max(b,c.getBoundingClientRect().bottom)});document.documentElement.setAttribute("data-bottom",b)</script></body></html>')
c=['google-chrome','--headless=new','--no-sandbox','--disable-gpu','--window-size=794,1123','--virtual-time-budget=8000']; u='file://'+b+'work/t67_print.html'
print('content ends at px', re.search(r'data-bottom="([\d.]+)"', subprocess.run(c+['--dump-dom',u],capture_output=True,text=True).stdout).group(1), 'of 1123, margin wanted 40')
subprocess.run(c+['--no-pdf-header-footer','--print-to-pdf='+b+'work/t67_sheet.pdf',u],capture_output=True)
