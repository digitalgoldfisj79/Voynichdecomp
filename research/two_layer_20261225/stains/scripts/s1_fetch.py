"""Fetch every page of MS 408 from Yale at 1400 px wide. -> ext_yale/img/NNN.jpg, work/pages.json"""
import json,os,subprocess,time
from concurrent.futures import ThreadPoolExecutor
B='/home/claude/stains/'; m=json.load(open(B+'ext_yale/manifest.json')); P=[]
for i,c in enumerate(m['items']): b=c['items'][0]['items'][0]['body']; l=c['label']; l=list(l.values())[0][0] if isinstance(l,dict) else str(l); P.append(dict(i=i,label=l,id=b['service'][0]['@id'],w=b['width'],h=b['height']))
json.dump(P,open(B+'work/pages.json','w'),indent=0); os.makedirs(B+'ext_yale/img',exist_ok=True)
def get(p):
    f=B+f"ext_yale/img/{p['i']:03d}.jpg"
    for t in range(4):
        if os.path.exists(f) and os.path.getsize(f)>20000: return 1
        subprocess.run(['curl','-s','-m','60','-o',f,f"{p['id']}/full/1400,/0/default.jpg"]); time.sleep(.3)
    return 0
if __name__=='__main__':
    with ThreadPoolExecutor(3) as e: r=list(e.map(get,P)); print(sum(r),'of',len(P)); print([p['label'] for p in P])
