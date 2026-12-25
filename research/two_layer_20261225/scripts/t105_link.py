import sys; src=open('/home/claude/fresh_20261223/scripts/t102_t96check.py').read().split("a,b=order(MSB,0)")[0]; exec(src)
m=order(MSB,1,60); print(f"{NAME_:8s} manuscript whole {m[0]:+.3f} (SD {m[1]:.3f})",end='')
OUT={'ms':m}
for a in('across_any1_lists1','across_any1_lists2'):
    z=[order(text(p),1,20)[0] for p in sorted(glob.glob(BASE+f'work/t105_txt/{NAME_}@{a} - *.txt'))]; s=np.hypot(np.std(z,ddof=1),m[1]); OUT[a]=(np.mean(z),np.std(z,ddof=1),(np.mean(z)-m[0])/s); print(f" | {a} {np.mean(z):+.3f} ({np.std(z,ddof=1):.3f}) gap {(np.mean(z)-m[0])/s:+.1f} SD",end='')
print(); pickle.dump(OUT,open(BASE+f'work/t105_link_{NAME_}.pkl','wb'))
