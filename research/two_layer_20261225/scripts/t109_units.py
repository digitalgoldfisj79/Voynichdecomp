"""T109: samples of 1,500 running units from period German, sorted-share curves"""
import pickle,collections,re,random,numpy as np,sys,importlib.util
B='/home/claude/fresh_20261223/'; S=pickle.load(open(B+'work/t105_all_ref.pkl','rb')); sc=pickle.load(open(B+'work/t105_scan.pkl','rb')); sc=sc if isinstance(sc,list) else sc[0]
OK=[r[2] for r in sc if str(r[4]).startswith(('14','15,1'))]; NAME={r[2]:r[6][:50] for r in sc}
s_=importlib.util.spec_from_file_location('slots',B+'scripts/t95_slots.py'); SL=importlib.util.module_from_spec(s_); s_.loader.exec_module(SL)
Y=pickle.load(open(B+'work/t105_counts.pkl','rb')); N=1500
def con(p): return p.startswith(('NN','NA','VV','ADJ','AD'))and not p.startswith('ADV')
V='aeiouy'
def units(T,rng):
    """T = list of (lemma,pos,spelling)"""
    w=[re.sub('[^a-z]','',a.lower().replace('$','s')) for _,_,a in T]; ok=[bool(x) and re.search(r'\w',t[2]) is not None and not t[1].startswith('$') for x,t in zip(w,T)]; W=[x for x,o in zip(w,ok) if o]; Q=''.join(W); lem=[(t[0] or x) for t,x,o in zip(T,w,ok) if o]; pos=[t[1] for t,o in zip(T,ok) if o]
    mix=[];i=0
    while i<len(Q)-1: k=1 if rng.random()<.5 else 2; mix.append(Q[i:i+k]); i+=k
    return {'content words':[l for l,p in zip(lem,pos) if con(p)],'every word':lem,'word as spelled':W,'last letter':[x[-1] for x in W],'last two':[x[-2:] for x in W],'last three':[x[-3:] for x in W],'ending from last vowel':[(re.search(f'[{V}]+[^{V}]*$',x) or re.search('.$',x)).group(0) for x in W],'first two':[x[:2] for x in W],'syllable':[m for x in W for m in re.findall(f'[^{V}]*[{V}]+(?:[^{V}]*$)?',x) or [x]],'letters':list(Q),'letter pairs':[Q[i:i+2] for i in range(0,len(Q)-1,2)],'letters and pairs mixed':mix}
def curve(v):
    n=len(v); return np.array(sorted(collections.Counter(v).values(),reverse=True))/n
def tv(a,b):
    m=max(len(a),len(b)); return .5*np.abs(np.pad(a,(0,m-len(a)))-np.pad(b,(0,m-len(b)))).sum()
def windows(v,k=3): 
    m=len(v)//N
    return [curve(v[i*N:(i+1)*N]) for i in ([0] if m==1 else [round(j*(m-1)/(min(k,m)-1)) for j in range(min(k,m))])] if m else []
if __name__=='__main__':
    rng=random.Random(109); BK=[k for k in OK if len(S[k])>2500]; print('books to 1450:',len(BK)); print('tags',collections.Counter(p for k in BK[:5] for _,p,_ in S[k]).most_common(25))
    C={}
    for k in BK:
        for u,v in units(S[k],rng).items():
            z=windows(v)
            if z: C[u,k]=z
    # recipe properties: medical books on disk, content words that answer a question of the closed list
    for m in('medium','coarse'):
        for k in('Ortolf','Admont','Breslau','Health 1443','GART 1487 full','Gart 1485 sample','Ulm wounds','Pfalzpaint'):
            z=windows([SL.MAPS[m][l] for l,p,_ in Y[k] if l in SL.MAPS[m]]); 
            if z: C['recipe properties, '+m,k]=z
    print({u:len([1 for a,_ in C if a==u]) for u in dict.fromkeys(a for a,_ in C)}); pickle.dump(C,open(B+'work/t109_curves.pkl','wb'))
