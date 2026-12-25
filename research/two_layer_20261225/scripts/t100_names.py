"""T100 part 3: do German plant names share second halves as often as pharma labels share endings?"""
import re,sys,json,random,collections,unicodedata,csv,io,contextlib,os,numpy as np
B='/home/claude/fresh_20261223/'; sys.path.insert(0,B+'scripts'); J=json.load(open(B+'ext_names/names.json')); import t78_tags as T
def fold(w):
    w=re.sub(r'\[=.*?\]','',w); w=re.sub(r'[\[\]\(\)]','',w); w=unicodedata.normalize('NFKD',w.lower().replace('ß','sz').replace('ſ','s').replace('æ','ae')); w=re.sub('[^a-z ]','',w).strip()
    for a,b in (('chr','kr'),('ch','ch'),('cz','tz'),('ck','k'),('burtz','wurtz'),('vurtz','wurtz'),('wurz','wurtz'),('wortz','wurtz'),('wotz','wurtz'),('kraut','krawt'),('krut','krawt'),('plu','blu'),('pluem','bluem'),('milich','milch'),('y','i')): w=w.replace(a,b)
    return re.sub(r'\s+',' ',w)
# Latin names out, by hand list of what is plainly German in Auslasser (a name is kept if its last word is German)
LAT=set('azarum affodilla pirola diapensia lupina mediana sigillum_beate_virginis lingua_ceruina polipodium penthafilon corona_regia fuga_demonum perforata herba_s_johanis egilops lilium_convallium lilium_album acorus cestron bethonica_fusca bethonica tapsus_barbatus consolida_regalis hermodactylus crux_xpi umblicus_veneris fel_terrae centawrea valeriana ewfrasia verbena_fusca arnoglossa plantago_minor scrofularia scariola millefolium jusquiamus milium_solis sponsa_solis solsequium esula_maius nasturtium portentilla esula_minor gratiosa benedicta_rubea ligwa_passerina filix solatrum morella wursa_pastoris sagwinaria pentafilon persicaria brunella consolida_minor ungula lac_beate_virginis herba_sancti_spiritus angelica tormentilla malua malua_agrestis dulce_saporis celidonia rubea_tinctorum origanum urtica_maior urtica_mortua_fusca trifolium_fuscum trifolium_album rappa alleluia acetosa vyola_in_prato primula_veris_alba barba_jouis_maior barba_jouis_minor illisuica peonia gentiana benedicta barba_hircina typtamus ligustica tanacetum buglossa zyzania papaver_agreste ysopus esula atriplex sinopis herba_mercurialis simphitum consolida_maior scabiosa amarum_dulce gens_zung menta_rubea mentha_crispis nepita auricula_muris fragula saxifraga morsus_daemonis kalendula virga_pastoris nardus andron marrubium candela centrum_galli serpillum'.split())
AU=[x.split('/')[0].strip() for x in J['auslasser'].split('|')]; AU=[a for a in AU if re.sub(r'\s+','_',re.sub(r'[\[\]\(\)]','',a.lower())) not in LAT and 'Namen von' not in a and 'Lingua' not in a and 'Crux' not in a]
TR=[]
for x in J['trier'].split('|'):
    p=re.sub(r'[()]','',x).split(' ',1)
    if len(p)==2: TR.append(p[1].split(' odir ')[0])
    elif re.search('(wortz|zunge|lauch|wurz)$',p[0].lower()): TR.append(p[0])
D=T.D['F205']; pos={}; [pos.setdefault(x[0],j) for j,x in enumerate(D['tokens'])]; GA=[]
for n,r in D['shift']:
    if n!='title': continue
    a,b=[pos[q] for q in (r.split('..')+[r])[:2]]; h=' '.join(x[1] for x in D['tokens'][a:b+1]); h=re.sub(r'\s+[Cc]ap[^a-z\s]*.*$|\s+Capitul.*$','',re.sub('[\ue000-\uf8ff\u200b\u200d]','',h))      # drop the chapter word and number
    h=[x for x in re.split(r'\s+oder\s+',h)[0].split() if not re.fullmatch('[ivxlcIVXLC.]+',x)]
    if len(h)>1: GA.append(h[-1])
N={}; 
for s,l in(('Auslasser',AU),('Trier',TR),('Gart 1485',GA)):
    for w in l:
        f=fold(w)
        if len(f)>3 and len(f.split())<=4 and not re.fullmatch('[ivxlc]+',f): N.setdefault(f,s)
names=sorted(N); print('from each list before merging',len(AU),len(TR),len(GA),GA[:12]); print('German names',len(names),collections.Counter(N.values())); last=[n.split()[-1] for n in names]
def halves(L):
    """second half = the longest ending of 3 or more letters shared by two different names; else the whole last word"""
    c=collections.Counter(w[-k:] for w in set(L) for k in range(3,len(w)+1)); return [next((w[-k:] for k in range(len(w),2,-1) if c[w[-k:]]>=2),w) for w in L]
KNOWN=['wurtz','krawt','bluem','blumen','blume','ripp','zungen','zung','mintz','mintzen','mint','lauch','nessel','milch','distel','klee','biletter','bletter','schlussel','ror','tee','gurttel','gurtel','trost','hirse','spart','liligen','brech','saft','baum','stein','schmalten','zitlose','holtz','papel','bappel','ampfer','ampffer','senff','saffran','krebs','feld','ribb','apfel','nusz','korn','har','bos','bis','chresse','kresse','kersse']
def comp(L): return [next((k for k in sorted(KNOWN,key=len,reverse=True) if w.endswith(k)),w) for w in L]
import t52_zl3b as Z
src=open(B+'scripts/t61_run.py').read().split("def recipes(g):")[0].replace("STAGE = sys.argv[1]","STAGE = 'x'"); KEEP=(names,last,halves,comp,N)
with contextlib.redirect_stdout(io.StringIO()): exec(src)
lab=first('pharma'); en=[split(w)[1] or w for w in lab]; fr=[split(w)[0] or '-' for w in lab]; names,last,halves,comp,N=KEEP; n=len(lab); rd=random.Random(100)
def curve(x): c=sorted(collections.Counter(x).values(),reverse=True); return len(c),c[0]/len(x),sum(c[:5])/len(x),sum(v==1 for v in c)/len(x)
print('pharma labels',n,'endings: different %d, commonest %.0f%%, five commonest %.0f%%, seen once %.0f%%'%((curve(en)[0],)+tuple(100*v for v in curve(en)[1:])),collections.Counter(en).most_common(6)); print('   fronts: different %d, commonest %.0f%%, five commonest %.0f%%, once %.0f%%'%((curve(fr)[0],)+tuple(100*v for v in curve(fr)[1:])),collections.Counter(fr).most_common(6))
rows=[['what','sample','different','2.5%','97.5%','commonest','five commonest','seen once']]; rows.append(['pharma label endings',n,curve(en)[0],'','']+[round(v,3) for v in curve(en)[1:]])
for nm,H in(('longest shared ending',halves),('known second words',comp)):
    m=min(n,len(names)); S=[]
    for _ in range(1000): L=rd.sample(last,m); S.append(curve(H(L)))
    S=np.array(S); full=H(last); print(f"names, {nm}: sample {m}: different {S[:,0].mean():.0f} (95% {np.percentile(S[:,0],2.5):.0f} to {np.percentile(S[:,0],97.5):.0f}), commonest {S[:,1].mean():.0%}, five commonest {S[:,2].mean():.0%}, once {S[:,3].mean():.0%} | commonest halves",collections.Counter(full).most_common(10)); rows.append(['German plant names: '+nm,m,round(S[:,0].mean(),1),np.percentile(S[:,0],2.5),np.percentile(S[:,0],97.5)]+[round(v,3) for v in S[:,1:].mean(0)])
csv.writer(open(B+'T100_names.csv','w')).writerows(rows); csv.writer(open(B+'T100_german_plant_names.csv','w')).writerows([['name, folded spelling','source','second half (known words)']]+[[a,N[a],c] for a,c in zip(names,comp(last))])
print(names[:60])
