s=open('t123_rules.js').read()
a=s.index("for(const k of ['n','D']) S[k]"); b=s.index("const extra=",a); s=s[:a]+s[b:]
open('t124_rules.js','w').write(s.replace('T123_rule_check.csv','T124_rule_check.csv').replace("build10","build11"))
