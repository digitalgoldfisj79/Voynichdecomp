"""Bruges ms. 593 (Hulsker 2022, text from Ed's Drive): keep the medieval text, drop the editor's notes. Counts only."""
import json,re,collections,pickle,sys
B='/home/claude/fresh_20261223/'; t=json.loads(open('/tmp/claude-tool-results/db271534-6e65-5f1c-b232-163810ff2b8f/mcp-Google_Drive-read_file_content-xvxamfkboaph-959ff8b5.txt').read())['fileContent']
i=t.rfind('Critical'); s=t[55500:t.find('7r Frankrijk')]; 
s=re.sub(r'\\\[.*?\\\]',' ',s,flags=re.S) if 1 else s     # words the editor carried over the page turn, printed twice
P=[p for p in re.split(r'\n\s*\n|(?=liber trotula)',s)]; K=[p for p in P if '\\]' not in p]; D=[p for p in P if '\\]' in p]
txt=' '.join(K); W=re.findall(r'[a-zà-ÿ]+',txt.lower()); c=collections.Counter(W); print('paragraphs kept',len(K),'dropped',len(D),'words',len(W),'types',len(c))
if len(sys.argv)>1:
    print(txt[:700]); print('...'); print(' '.join(p[:80] for p in D[:4])); print(' '.join(f'{w}:{n}' for w,n in c.most_common(620)))
pickle.dump(W,open(B+'work/t107_dutch.pkl','wb'))
