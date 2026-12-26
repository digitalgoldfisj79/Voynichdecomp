"""T144: pick one 120-word stretch from each of six unseen books by dice (seed 20261226). -> work/unseen.json"""
import pickle,json,random,re
B='/home/claude/fresh_20261223/'; D=pickle.load(open(B+'work/t105_all_ref.pkl','rb')); R=random.Random(20261226)
BK=[('F167','herbal','Herbal and recipes, Cologne area, 1511'),('F120','wound recipes','Ulm book of wounds, late 15th c.'),('F219','moon book','Mondbuch, c. 1400-20'),('F137','forbidden arts','Hartlieb, Book of all forbidden arts, 1465'),('F010','building craft','Roritzer, On the right making of pinnacles, 1486'),('F002','merchant book','Runtinger, trade book, 1383-1407')]; out=[]
for b,g,t in BK:
    d=D[b]
    while True:
        i=R.randrange(300,len(d)-400)
        for j in range(i,i+200):
            if d[j][2][:1].isupper() and re.search(r'[.:/;]\s*$',d[j-1][2]+' ') or d[j][2][:1] in '¶' or (d[j][2][:1].isupper() and d[j][1] in('KOUS','APPR','KON','ADV','PTKNEG','VVIMP','DDART','DIART','PAVAP') ): break
        s=d[j:j+120]
        if len(s)==120 and sum(bool(x[0]) for x in s)>=70: break
    out.append(dict(book=b,genre=g,title=t,start=j,tokens=[list(x) for x in s])); print(f'--- {b} {g} from token {j}, {sum(bool(x[0]) for x in s)} of 120 with a dictionary form'); print(' '.join(x[2] for x in s))
json.dump(out,open('/home/claude/gen2/work/unseen.json','w'),ensure_ascii=False)
