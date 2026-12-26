"""T144: Greshko's 42 measures (Gaskell and Bowern's script, unmodified) on a set of texts. run(dict name->list of books, half or None) -> distances from the same sides of the manuscript"""
import os,subprocess,shutil,csv,sys,re,json,numpy as np,collections
sys.path.insert(0,'/home/claude/gen2/scripts'); B='/home/claude/fresh_20261223/'; G=B+'ext_naibbe/repo/figure_utils/gaskell_bowern_2022/'; rd=lambda p:list(csv.DictReader(open(p,encoding='utf-8',errors='replace')))
enc=rd(G+'results/metrics_enciphered.csv'); K=[k for k in enc[0] if k!='text']; val=lambda r:np.array([float(r[k]) for k in K]); SD=np.array([val(r) for r in enc]).std(0,ddof=1); OK=re.compile('[a-wyz]+')
def raw(sets,tag,pick=None):
    """texts -> vectors in his reference spreads; two processes"""
    W='/home/claude/gen2/work/m42/'+tag; shutil.rmtree(W,ignore_errors=True); P=[]
    names=[(k,i) for k in sets for i in range(len(sets[k]))]
    for c in(0,1):
        d=f'{W}/{c}/p'; os.makedirs(d)
        for k,i in names[c::2]:
            L=[[w for w in l if OK.fullmatch(w)] for q,p in enumerate(sets[k][i]) if pick is None or q in pick for l in p]; open(f'{d}/{k}@{i:02d}.txt','w').write('\n'.join(' '.join(l) for l in L if l)+'\n')
        P.append(subprocess.Popen(['python3',B+'work/t126/seeded.py',str(11+c),G+'stats.py','./p/*.txt'],cwd=f'{W}/{c}',env=dict(os.environ,PYTHONPATH=B+'work/t126/shim2'),stdout=open(f'{W}/{c}/log','w'),stderr=subprocess.STDOUT))
    [p.wait() for p in P]; V=collections.defaultdict(list)
    for c in(0,1):
        for r in rd(f'{W}/{c}/metrics.csv'): V[re.sub('.txt$','',os.path.basename(r['text'])).split('@')[0].split('\\')[-1]].append(val(r)/SD)
    return {k:np.array(v) for k,v in V.items()}
def dist(V,T): return {k:np.linalg.norm(v-T,axis=1) for k,v in V.items()}
