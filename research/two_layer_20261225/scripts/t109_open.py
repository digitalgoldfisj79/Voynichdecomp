"""T109 phase 2: the manuscript, ZL3b, five sections; plain cuts; fronts; whole vords; our builds; mixing curve; election tables"""
import os,sys,io,contextlib,glob,csv
with contextlib.redirect_stdout(io.StringIO()):
    exec(open('/home/claude/fresh_20261223/scripts/t109_freeze.py').read().split("if __name__=='__main__'")[0]); G9=dict(verdict=verdict,tv=tv,curve=curve,FAM=FAM,units=units,windows=windows,S9=S,DEV=DEV,NAME=NAME); LIM=pickle.load(open(B+'work/t109_frozen.pkl','rb'))[2]
    os.environ['SECN']='herbalB'; BASE_=B; exec(open(BASE_+'scripts/t90_a74.py').read().split("os.makedirs(BASE + 'work/t74_txt'")[0])
globals().update(G9); SEC5={'herbal A':('H','A','P'),'pharma':('P','A','P'),'herbal B':('H','B','P'),'stars':('S','B','P'),'quire 13':('B','B','P')}
WD={s:[w for _,ls in _lay(d) for _,l in ls for w in l if re.fullmatch('[a-wyz]+',w)] for s,d in SEC5.items()}; print({s:len(v) for s,v in WD.items()})
CUT={'our endings':lambda w:split(w)[1] or '-','last glyph':lambda w:glyphs(w)[-1],'last two glyphs':lambda w:''.join(glyphs(w)[-2:]),'last three glyphs':lambda w:''.join(glyphs(w)[-3:]),'fronts':lambda w:split(w)[0] or '-','first glyph':lambda w:glyphs(w)[0],'whole vords':lambda w:w}
def wins(v,N_=1500):
    m=max(1,len(v)//N_); return [v[i*N_:(i+1)*N_] for i in range(m)]
rows=[['cut','section','windows','nearest family','nearest unit','distance','limit','verdict','second family','distance']]
def say(tag,s,vs):
    D=[verdict(curve(v))[3] for v in vs]; d={u:np.mean([x[u] for x in D]) for u in D[0]}; fam={f:min(d[u] for u in us) for f,us in FAM.items()}; o=sorted(fam,key=fam.get); u=min(FAM[o[0]],key=d.get); sd=np.std([min(x[k] for k in FAM[o[0]]) for x in D],ddof=1) if len(D)>1 else float('nan'); ok=fam[o[0]]<=LIM[o[0]]; rows.append([tag,s,len(vs),o[0],u,round(fam[o[0]],3),round(LIM[o[0]],3),'RESEMBLES' if ok else 'NONE OF THESE',o[1],round(fam[o[1]],3)]); print(f"  {s:12s} {o[0][:34]:34s} ({u}) {fam[o[0]]:.3f} limit {LIM[o[0]]:.3f} {'RESEMBLES' if ok else 'none':9s} | next {o[1][:30]} {fam[o[1]]:.3f} | kinds {np.mean([len(set(v)) for v in vs]):.0f} | content words {d['content words']:.3f} letters {d['letters']:.3f} (n {len(vs)}, SD {sd:.3f})"); return d
for cn,fn in CUT.items():
    print('##',cn); [say(cn,s,wins([fn(w) for w in v])) for s,v in WD.items()]
print('## known answers: our builds (content words + filler), endings')
for a in('own','fitted'):
    for s,n in(('herbalB','herbal B'),('stars','stars'),('bathing','quire 13')):
        vs=[wins([CUT['our endings'](w) for w in open(p).read().split()])[0] for p in sorted(glob.glob(BASE_+f'work/t108_txt/{s}@{a} - *.txt'))]; say('build '+a,n,vs)
for p in sorted(glob.glob(BASE_+'work/t90n_txt/*')+glob.glob(BASE_+'work/t90_txt/*aibbe*'))[:0]: pass
print('## mixing curve: word endings with a share of content words, 12 held-out books'); r=random.Random(9); bk=[k for k in sorted({k for _,k in C}) if k.startswith('F') and k not in DEV and ('content words',k) in C][:12]
for q in(0,.2,.4,.6,.8,1):
    J=collections.Counter()
    for k in bk:
        U_=units(S9[k],r); a,b=U_['ending from last vowel'],U_['content words']; J[verdict(curve([('c',r.choice(b)) if r.random()<q else ('e',r.choice(a)) for _ in range(1500)]))[0][:30]]+=1
    print(f'  {q:.0%} content words:',dict(J))
rowsT={'going to bathe (Vat. lat. 3096)':'bmmbbmmobmmb','going to bathe (Pal. lat. 1390)':'mmmbbmmobmmb','making a bath (Pal. lat. 1390)':'ombbbmmbbmob','weaning (Vat. lat. 3096)':'bbobmbobmbob','bathing (Tabsira)':'GGBGGBGGBNNB'}
z=''.join(rowsT.values()).upper().replace('M','B2'); 
say('election tables, bare answers','five rows',[list(''.join(v.upper() for v in rowsT.values()))]); say('election tables, question with answer','five rows',[[k+c for k,v in rowsT.items() for c in v]])
csv.writer(open(BASE_+'T109_results_table.csv','w')).writerows(rows); pickle.dump(WD,open(BASE_+'work/t109_words.pkl','wb'))
