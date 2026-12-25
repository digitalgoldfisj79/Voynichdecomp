"""T120 D: sheets for the unseen sides, counted only on pages that were already in use. -> work/t120_hold.json"""
import sys,os,json; OUT={}
import subprocess
if len(sys.argv)>1:
    NEW=sys.argv[1]; OLD=dict(baths='bathing',herbalA='herbalA',herbalB='herbalB',rosettes='stars')[NEW]; os.environ['SECN']=OLD; NEWLISTS=True; PF_ROW='other'; BASE_='/home/claude/fresh_20261223/'; exec(open(BASE_+'scripts/t116_lib.py').read()); import t119_sections as Q
    S=Q.lay()[0]; ALL={f:ls for v in S.values() for f,ls in v}; HO=dict(baths=['f76r'],herbalB=['f65v','f66r'],herbalA=['f1r','f58r','f58v'],rosettes=['f85r1','f86v6','f86v5'])[NEW]
    cnt_=[p for p in S[NEW] if p[0] not in('f76r','f65v','f85r1','f86v5','f86v6')]; w=[(f,ALL[f]) for f in HO]
    if NEW=='rosettes': BOOK={0:['Mainau c1400','Nature c1350']}
    import re; mm=lambda w:(lambda x:'?' if 'm' in x or 'g' in x else x)(re.sub('m$','r',w)); HL=[w,[(f,[(p,[mm(x) for x in l]) for p,l in ls]) for f,ls in cnt_]]; CACHE.clear(); UU.clear(); o=dict(o,n=60,rows='R10',frows='R10'); o=dict(o,n=min(60,len(tables(0,o)[1]))); CACHE.clear(); UU.clear(); res,strip,ft,bt,oj,cj,cells=tables(0,o); SQ=seqs(o['words'],o['n'])
    json.dump(dict(strip=list(strip),fill=list(res),bare=cj,ft=ft,fr={f'{r}|{k}':[d[t] or '-' for t in range(18)] for (r,k),d in bt.items() if r!='any'},cells=cells,seq=[list(map(int,b)) for b in SQ[0]],counted=[[ [int(bool(p)),l] for p,l in ls] for _,ls in cnt_],written=[[f,[[int(bool(p)),l] for p,l in ls]] for f,ls in w]),open(BASE_+f'work/t127hold_{NEW}.json','w')); print(NEW,'entries',cells,'counted on',sum(len(l) for _,ls in cnt_ for _,l in ls),'writes',[(f,sum(len(l) for _,l in ls)) for f,ls in w])
