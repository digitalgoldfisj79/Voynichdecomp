"""LOOKED AT, NOT A TEST: which unit of period German leans as hard as the endings? shares of what the 78 commonest cover"""
import pickle,collections,re,csv
B='/home/claude/fresh_20261223/'; Y=pickle.load(open(B+'work/t105_counts.pkl','rb')); R=list(csv.reader(open(B+'T108_lean.csv')))
def top(v,nm):
    c=collections.Counter(v).most_common(78); s=sum(n for _,n in c); R.append([nm]+[round(100*sum(n for _,n in c[:k])/s,1) for k in(1,2,4,10)]+[len(c)]); print(f'{nm:40s}',R[-1][1:])
for k in('Breslau','Health 1443','Mainau c1400'):
    W=[re.sub('[^a-z]','',a.lower()) for _,_,a in Y[k]]; W=[w for w in W if w]; T=''.join(W)
    top(list(T),k+', single letters'); top([T[i:i+2] for i in range(0,len(T)-1,2)],k+', letter pairs'); top([w[-2:] for w in W],k+', last two letters of a word'); top([''.join(re.findall('[aeiouy]+[^aeiouy]*$',w)) for w in W],k+', word ending from last vowel')
    top([m for w in W for m in re.findall('[^aeiouy]*[aeiouy]+(?:[^aeiouy]*$)?',w)],k+', syllables (rough cut)')
csv.writer(open(B+'T108_lean.csv','w')).writerows(R)
