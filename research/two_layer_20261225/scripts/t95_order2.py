"""T95 order check, done properly: the project's own split(), known-answer controls, doubles removed. args: section"""
import os,sys,glob,pickle; os.environ['SECN']=sys.argv[1]; SEC_=sys.argv[1]
import io,contextlib
with contextlib.redirect_stdout(io.StringIO()): exec(open('/home/claude/fresh_20261223/scripts/t90_a74.py').read().split("os.makedirs(BASE + 'work/t74_txt'")[0])
R_=random.Random(9595)
def ends(L): return [[('daiin' if w=='daiin' else split(w)[1] or w) if re.fullmatch('[a-wyz]+',w) else '?' for w in l] for l in L]
def mi_(L,skip):
    J=collections.Counter((a,b) for l in L for a,b in zip(l,l[1:]) if not(skip and a==b)); n=sum(J.values()); A=collections.Counter(); C=collections.Counter()
    for (a,b),k in J.items(): A[a]+=k; C[b]+=k
    return sum(k/n*math.log2(k*n/A[a]/C[b]) for (a,b),k in J.items())
def net(L,skip=False,N=40):
    t=[mi_([R_.sample(l,len(l)) for l in L],skip) for _ in range(N)]; return mi_(L,skip)-np.mean(t),np.std(t,ddof=1)
rd_=lambda p:ends([l.split() for l in open(p)])
def grp(pat,k=5): return [rd_(p) for p in sorted(glob.glob(BASE+pat))[:k]]
MS_=ends([l for pg in MSB for l in pg]); a,b=net(MS_); c,d=net(MS_,True); half_=len(MS_)//2; h1,h2=net(MS_[:half_])[0],net(MS_[half_:])[0]
print(f"{SEC_}: MANUSCRIPT {a:+.3f} bits (null SD {b:.3f}, ratio {a/b:.1f}); same ending twice left out {c:+.3f} ({c/d:.1f}); halves {h1:+.3f} {h2:+.3f}")
for n,pat in (('build',f'work/t95_txt/{SEC_}@medium78_h5t6_single_f1_w2_final - *.txt'),('Naibbe his',f'work/t90_txt/{SEC_}_his - *.txt'),('Naibbe refitted',f'work/t90_txt/{SEC_}_refit - *.txt')):
    G_=grp(pat); x=[net(L)[0] for L in G_]; y=[net(L,True)[0] for L in G_]; z=[net([R_.sample(l,len(l)) for l in L])[0] for L in G_]; print(f"   {n:16s} {np.mean(x):+.3f} (SD {np.std(x,ddof=1):.3f}) | twice left out {np.mean(y):+.3f} | its own vords shuffled inside lines {np.mean(z):+.3f}")
# dose: how little order could be seen? build lines with a share of lines left in order, the rest shuffled
L=grp(f'work/t95_txt/{SEC_}@medium78_h5t6_single_f1_w2_final - *.txt',3); print('   build with only part of the lines in German order:',{q:round(float(np.mean([net([l if R_.random()<q else R_.sample(l,len(l)) for l in K],N=20)[0] for K in L])),3) for q in(0,.1,.25,.5,1)})
