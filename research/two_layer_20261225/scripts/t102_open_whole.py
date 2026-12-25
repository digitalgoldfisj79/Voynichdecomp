"""T102 phase 2: the manuscript, opened once"""
exec(open('/home/claude/fresh_20261223/scripts/t102_blind.py').read().split("if __name__")[0])
import csv; S=('herbalB','stars','bathing','herbalA','pharma'); M={s:pickle.load(open(B+f'work/t102_whole_{s}.pkl','rb')) for s in S}; rng=random.Random(102); K=40; R=[['pair','version','ratio','null SD','ratio to SD','within a','within b']]; keep={}
def pair(a,b,shape,perm=400):
    X,Y,od=lean(M[a],M[b]); G=shapes(od); fn=(lambda P:phi_shape(P,K,G)) if shape else (lambda P:phi(P,K,'next')); r=compare2(X,Y,K,fn,rng,perm,6,40); R.append([a+' / '+b,'shape habits taken out' if shape else 'as it stands']+[round(float(r[k]),3) for k in('ratio','sd','z','wx','wy')]); print(a,b,'shape' if shape else 'raw',{k:round(float(v),3) for k,v in r.items()},flush=True); keep[(a,b,shape)]=(X,Y,od,fn,r); return r
B3=[('herbalB','stars'),('herbalB','bathing'),('stars','bathing')]
for shape in(0,1):
    z=[pair(a,b,shape) for a,b in B3]; m=np.mean([x['ratio'] for x in z]); i=np.sqrt(sum(x['sd']**2 for x in z))/3; t=np.mean([x['sd'] for x in z]); print(f"THREE-PAIR MEAN {'shape' if shape else 'raw'} {m:+.3f} null SD {i:.3f} (names swapped separately in each pair) to {t:.3f} (tied): {m/i:.1f} to {m/t:.1f}"); R.append(['mean of the three','shape habits taken out' if shape else 'as it stands',round(m,3),round(i,3),round(m/i,2),'',''])
    pair('herbalA','pharma',shape)
print('exploratory, across the two languages:'); [pair(a,b,0,200) for a in('herbalA','pharma') for b in('herbalB','stars','bathing')]
print('which neighbours carry it (stars / bathing, as it stands):'); X,Y,od,fn,r=keep[('stars','bathing',0)]; P=fn(X)*fn(Y); [print('  ',od[i//K],od[i%K],round(P.flat[i]/P.sum(),3),'oftener' if fn(X).flat[i]>0 else 'rarer') for i in np.argsort(-P.ravel())[:14]]
csv.writer(open(B+'T102_manuscript_whole_vords.csv','w')).writerows(R); pickle.dump({k:v[4] for k,v in keep.items()},open(B+'work/t102_open_whole.pkl','wb'))
