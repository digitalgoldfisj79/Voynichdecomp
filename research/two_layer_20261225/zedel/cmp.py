import json,re,glob,difflib,html
F='/home/claude/voynichdecomp/research/two_layer_20261225/'; a=open(F+'sim/build11/engine.js').read(); b=open('/tmp/zedel/js_zedel.js').read()
def norm(s): return [re.sub(r'\s+',' ',re.sub(r'//.*','',l)).strip() for l in s.split('\n') if re.sub(r'//.*','',l).strip()]
A,B=norm(a),norm(b); print('engine lines',len(A),'site lines',len(B)); d=[l for l in difflib.unified_diff(A,B,lineterm='',n=0) if not l.startswith(('---','+++','@@'))]; print('\n'.join(x[:230] for x in d[:60]))
