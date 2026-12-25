"""T119: Ed's sections, every folio side of ZL3b placed once. name -> list of (folio side, [(first line of a paragraph?, [vords])])"""
import re,sys; sys.path.insert(0,'/home/claude/fresh_20261223/scripts'); import t52_zl3b as _Z; _PG=_Z.parse()
ORDER=['herbalA','herbalB','astro','text','zodiac','baths','rosettes','pharma','stars']; NAMES=dict(herbalA='Herbal A',herbalB='Herbal B',astro='Astronomy',text='Text and marginalia',zodiac='Zodiac',baths='Baths',rosettes='Rosettes',pharma='Pharmaceutical',stars='Stars')
def where(f,p):
    if f=='fRos' or not re.match(r'f\d',f): return 'rosettes'
    n=int(re.match(r'f(\d+)',f)[1]); I=p['I']
    if f in('f1r','f58r','f58v','f66r'): return 'text'
    if f=='f57v' or 67<=n<=69 or f.startswith('f70r'): return 'astro'
    if I=='Z': return 'zodiac'
    if 75<=n<=84: return 'baths'
    if n in(85,86): return 'rosettes'
    if n>=103: return 'stars'
    if I=='P': return 'pharma'
    if I=='H': return 'herbalA' if p['L']=='A' else 'herbalB'
def lay():
    S={k:[] for k in ORDER}; left=[]
    for f,p in _PG.items():
        if f=='f116v': continue
        L=[(lo['first'],[x for s in lo['segs'] for w in s for x in w.split(',') if x]) for lo in p['loci'] if lo['type'] in 'CRP']; L=[(a,l) for a,l in L if l]; k=where(f,p)
        if L and k: S[k].append((f if re.match(r'f\d',f) else 'f86v9',L))
        elif L: left.append(f)
    return S,left
if __name__=='__main__':
    S,left=lay(); print('left out',left)
    for k in ORDER: print(f"{NAMES[k]:20s} {len(S[k]):3d} sides {sum(len(l) for _,ls in S[k] for _,l in ls):6d} vords  {len({re.match(r'f[0-9]+',f)[0] for f,_ in S[k]})} folios ",' '.join(f for f,_ in S[k])[:150])
    print(sum(len(l) for k in S for _,ls in S[k] for _,l in ls))
