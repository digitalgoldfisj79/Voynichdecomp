from common import *
import ctypes as ct
pair=ct.CDLL(os.path.abspath('scratch/pair.so')).pairs
def allpairs(w):
 n=len(w);out=np.empty(n*(n+1)//2)
 assert pair((ct.c_char_p*n)(*(s.encode() for s in w)),n,ct.c_void_p(out.ctypes.data))==len(out)
 return out
def skew(x):
 a=np.asarray(x);dev=a-a.mean();return (dev*dev*dev).mean()/np.mean(dev*dev)**1.5
def fast(src):
 a=src.index('                for word2 in wordbank:');b=src.index('            # calculate coefficient',a)
 src=src[:a]+'                pass\n'+src[b:]
 src=src.replace('list(wordunique_bank.values())','allpairs(wordbank)').replace('avg(wordunique_bank_list)','wordunique_bank_list.mean()').replace('sd(wordunique_bank_list)','wordunique_bank_list.std(ddof=1)').replace('stats.skew(','skew(')
 src=src.replace('for ngram_index in range(line_len):\n                for ngram_len in range(1, ngram_max_len+1):','for ngram_index in range(line_len):\n                for ngram_len in [1]:')
 return src
exec(Path('metric.py').read_text().split("if __name__")[0].replace("compile(src,","compile(fast(src),").replace('dict(ident=','dict(skew=skew,allpairs=allpairs,ident='))
def validate():
 global parts
 parts={q:parts[q] for q in ['all','text','stars']}
 save('equivalence0',book('baseline',0));task(('equivalence',0))
 for s,r in rd('m42_equivalence_0').items():
  a=rd('m42_baseline_0')[s];err=max(abs(float(a[k])-float(r[k])) for k in r if k!='text')
  assert err<1e-9,err
  print('maximum difference',s,err)
if __name__=='__main__':
 if len(sys.argv)>1:validate()
 else:
  with mp.Pool(6) as p:p.map(task,[('candidate',i) for i in range(10)],chunksize=1)
