"""T86: commonest concept in Ortolf, the Admont Bartholomaeus and the Breslau Arzneibuch, by spelling. No Voynich text opened."""
import re, collections, csv, pickle, os, importlib.util
B='/home/claude/fresh_20261223/'; s=importlib.util.spec_from_file_location('v',B+'scripts/t86_vocab.py'); V=importlib.util.module_from_spec(s); s.loader.exec_module(V)
P={ # normalised spellings: v,w->u  y,j->i  accents dropped
'admin/drink':(r'^(ge|ze|zu|aus)*(k|t)[rt]?t?[iau]n(ck|chk|ch|k|c)(e|en|t|et|est|ent|ene|enen|es|s|in|it)?$',r'^kr|^trunk?ck?h?k?e?n?$|^truncken|^trunken$|^trunchken$|^tuin|^tunck|^tunchk|^tunkel'),
'admin/take':(r'^(ge|ze|ein)*(nim|nimm|neme|nem|nemen|nempt|nemet|nement|nemin|nimt|nimpt|nimet|nimit|nimest|nomen|numen)$',r'^$'),
'admin/take (use)':(r'^(ge|ze)?(nutz|nutzz|nucz|nuz)(e|en|et|t|it|ent|est|in)$',r'^$'),
'part/leaf':(r'^(b|p)let+er(e|en|n|in)?$|^(b|p)lat$|^(l[ao]u[bp])(e|er|ir|es)?$',r'^$'),
'admin/give':(r'^(ge|ze)?(gib|gibe|gip|gibt|gibet|gibit|geb|gebe|geben|gebent|gebin|gibs|gibst|gebet)$',r'^$'),
'admin/eat':(r'^(ge|ze|zu)*g?(ess|ezz|iss|izz|es|is)(e|en|ene|ent|et|t|in|ens|it|est)$|^ze?zzen$|^(s|sch)p(ei|i)sz?e?n?$|^kost$|^ess$|^geeszen$',r'^(est|ist|isen|esen|ise|ese|esin|isin|eset|gesen|gest|gist|isse|esest|isene)$'),
'med/heat':(r'^(ze)?hi(tz|cz)|^(ze|ge)?[hb]ei(sz|h|ht|sser|zzer|cz)(e|er|en|em|es|t)?$|^(ze)?(hais|hai[sz]+(e|er|en|em|es))$|^heiz(e|er|em|eme|en|ez|ir|iz|in|im)?$|^(ze|er)?u(ar|er)m(e|en|em|er|es|s|en|in|ir|t)?$',r'^(uerme?n?s?|beih|beiht|heiht|heihet|heiszt|haisse?t?|uermt)$'),
'med/cold':(r'^(ze|er)?(k|ch)(a|e)l(t|d|tt|dt)(e|en|er|em|es|s|in|ir|iz|eme|est|n)?$',r'^$'),
'med/head':(r'^(h|b)(au|ou)(bi?e?|p|pp)t',r'^$'),
'med/blood':(r'^(ge)?(b|p)lu(e|n)?(t|cz|ts)',r'^(plunder|blutspei|pluten?unge)'),
'med/urine':(r'^har(n|m|um|un)',r'^harme?n?st'),
'med/humour':(r'^(b|f|u)(eu|u|au|iu)cht|^feicht',r'^uuchten?berg'),
'med/stomach':(r'^mag(en|in|ens|ins|ene)$',r'^$'),
'med/pain':(r'^uee?$|^uee?tag|^s(ch)?mer[tzc]+(e|en|n)?$|^sm?er[cz]en$',r'^$'),
'med/eye':(r'^(au|ou)g(e|en|in|n)$',r'^$'),
'med/female':(r'^(f|u)r(au|ou|o)(e|u)?(n|en|e|un)?$|^u(ei|i)(b|p)(e|es|en|er|s|ern)?$',r'^(fro|uro|uip|)$' if False else r'^(fro|uro|fron|uron)$'),
'med/wound':(r'^u?uu(n|nn)(d|t|tt|dt)(e|en|er|n|in)?$',r'^$'),
'med/child':(r'^(k|ch)in(t|d)(e|er|es|en|s|ern|lein)?$',r'^$'),
'med/liver':(r'^leber(n|e|en|s)?$',r'^$'),
'med/mouth':(r'^mun(d|t)(e|es|s)?$',r'^$'),
'med/sleep':(r'^(ge|ze|ent)?s(ch)?l(a|e)ff?(e|en|et|t|fet|in)?$',r'^$'),
'med/chest':(r'^(b|p)rust(e|en)?$',r'^$'),
'med/bile':(r'^gall(e|en)?$|^coler',r'^colericus|^colica'),
'med/phlegm':(r'^(f|ph)leu?g?m',r'^flemm?atic'),
'med/digestion':(r'^(uer|un|ge)*(deu|teu|dau|tau|duu)(u|e|t|un|en|et|ung|eu)',r'^(teut|deut|teuf|tauch|tauben|taube|deutsch|teuer|tauf|dauch|dauon|deuten|daum|taube)'),
'med/swelling':(r'^(ge)?s(ch)?uu?(u|o|e|i)?l(s|l)',r'^s(ch)?ue?u?ell|^suel(ich|her|h)|^sul|^schull|^suls'),
'med/ulcer':(r'^(ge)s(ch)?uer',r'^$'),
'med/fever':(r'^fieber|^fiebers?$|^ritt?en?$|^riten$|^biuer$|^iiuer$|^quartan|^tertian|^terciane|^cotidian',r'^$'),
'med/womb':(r'^muter$|^matri[xc]|^matrice$',r'^$'),
'med/tooth':(r'^zan(d|t|e|en|es)?$|^z(e|a)n(d|e|en|in)$',r'^zant$' if False else r'^$'),
'med/bowel':(r'^(ge)?(d|t)arm(e|en|es|s)?$|^gedermn?e?$',r'^$'),
'prep/Cook or decoct':(r'^(ge|ze|uer|ab)?(seu(d|t)(e|et)?|sied(e|en|et|s|in)?|sute?|sudet|sot(t)?(en|in|ten)?|sode?|ssotten)$',r'^$'),
'prep/Divide solids':(r'^(ge|ze|zer|zu)*sto(s|z|sz|ss|zz|h)(e|en|et|in|t|it|n|sen)?$|^(ge)?(b|p)ul(u|f)e?r|^(zer|ze|ge)?r(ei|i)b(e|en|et|t)?$|^mull(e|en)?$|^zerstos',r'^$'),
'prep/Combine ingredients':(r'^(ge|uer|zu)*(mis?ch|menge?)(e|en|et|t|it|in)?$|^(ge|uer)?muscht?$',r'^(mich|menig)$'),
'admin/apply':(r'^(auf|ge)?(leg|leit|leget)(e|en|s|et|t|in|ts)?$',r'^(leite?n?s?|leitt)$'),
'admin/smear':(r'^(be|ge)*(streich|strich|strei)(e|en|et|t|s|in|nt)?$|^(ge|be)?s(ch)?mi(r|er)(e|b|be|en|t|et)?$',r'^$'),
'admin/poultice':(r'^(pf|p|ph)last',r'^$'),
'part/juice':(r'^saff?(t|e|ft|tes|ts|t|es)?(es)?$|^safftes$|^saft(es|s)?$',r'^$'),
'part/root':(r'^uur(tz|cz|z|tze|ze|tzz)(e|el|en|eln|ele|elen|ln|n)?$',r'^$'),
'part/seed':(r'^sam(en|e|ens|in|ene|es)$|^(lein|lin)sam|^(lin)sat$',r'^$'),
'part/herb':(r'^(k|c|ch)r(au|u|eu)tt?(e|er|es|s|ern)?$',r'^$'),
'part/flower':(r'^(b|p)lum(e|en)?$|^plue(d|t)e?$|^(b|p)luede?$',r'^pluete?$')}
R={c:(re.compile(a),re.compile(b)) for c,(a,b) in P.items()}
def run(k,part=None):
    W=V.words('ortolf' if k.startswith('ortolf') else k)
    if k.startswith('ortolf'):
        t=open(V.D+V.F['ortolf'],encoding='utf8').read(); i=re.search(r'Das\s+erst\s+blat',t).start()
        n0=len(re.findall(r'[^\W\d_]+(?:[\u0300-\u036f]+[^\W\d_]*)*',re.sub(r'[=\-¬⸗]\s*\n\s*','',t[:i]))); W=W[n0+3:]; N=[n for _,n in W]; e=[j for j in range(len(N)-12) if N[j]=='nimpt' and N[j+2]=='end' and 'ortolff' in N[j:j+14]]; assert len(e)==1,e
        W=W[:e[0]] if k=='ortolf' else W[e[0]:]; print('contents list dropped:',n0,'words; text now starts:',' '.join(a for a,_ in W[:12]))
    C=collections.Counter(); S=collections.defaultdict(collections.Counter)
    for a,n in W:
        for c,(p,q) in R.items():
            if p.search(n) and not q.search(n):
                if c=='part/leaf' and k.startswith('ortolf') and n in('blat','plat'): continue   # running heads and the uvula, seen by eye
                C[c]+=1; S[c][n]+=1; break
    return len(W),C,S,W
if __name__=='__main__':
    full={k:run(k) for k in ('ortolf','ortolf_appendix','admont','breslau')}; out={k:v[:3] for k,v in full.items()}; pickle.dump({k:(n,dict(C),{a:dict(b) for a,b in S.items()}) for k,(n,C,S) in out.items()},open(B+'work/t86.pkl','wb'))
    for k,(n,C,S) in out.items():
        print(f'\n## {k}: {n} words, {sum(C.values())} concept words'); r=0
        for c,v in C.most_common(): r+=1; print(f'{r:2d} {c:26s}{v:5d} {v/n*1000:5.1f}/1000 | '+' '.join(f'{a}:{b}' for a,b in S[c].most_common(16)))

    print('\n## leaf / drink / take'); rows=[]
    for k,(n,C,S) in out.items():
        a={x:C[y] for x,y in (('leaf','part/leaf'),('drink','admin/drink'),('take','admin/take'),('use','admin/take (use)'))}; o=sorted([('leaf',a['leaf']),('drink',a['drink']),('take',a['take'])],key=lambda z:-z[1]); d=o[0][1]-o[1][1]; sd=(o[0][1]+o[1][1])**.5
        tot=C['admin/take']+C['admin/take (use)']; m=collections.Counter(C); m['admin/take']=tot; del m['admin/take (use)']; top=m.most_common(4)
        print(k,n,a,'lead',o[0][0],'by',d,'count SD',round(sd,1),'ratio',round(d/sd,1),'| top with use counted as take:',top); rows.append([k,n,a['leaf'],a['drink'],a['take'],a['use'],o[0][0],d,round(sd,1),round(d/sd,1),'; '.join(f'{x} {y}' for x,y in top)])
    csv.writer(open(B+'T86_results_table.csv','w')).writerows([['book','words','leaf','drink','take (nemen)','use (nutzen)','leader of the three','lead','count SD','ratio','four commonest concepts']]+rows)
    import random
    for c in ('admin/take','admin/drink','admin/eat'):
        W=full['ortolf'][3]; p,q=R[c]; J=[j for j,(_,n) in enumerate(W) if p.search(n) and not q.search(n)]; random.Random(86).shuffle(J); print('\n--',c,len(J))
        for j in J[:30]: print('  ',' '.join(a for a,_ in W[max(0,j-5):j]),'['+W[j][0]+']',' '.join(a for a,_ in W[j+1:j+5]))
    W=full['ortolf'][3]; print('\nnear misses:',collections.Counter(n for _,n in W if re.search(r'(tri|tra|ttin|ttan|tan|tin)[a-z]*(ck|k)|^[a-z]?em[ea]n$|^n[a-z]m$|^[a-z]im$',n)).most_common(70))
