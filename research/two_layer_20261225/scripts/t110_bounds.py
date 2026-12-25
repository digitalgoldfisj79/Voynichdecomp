src=open('/home/claude/fresh_20261223/scripts/t110_open.py').read().split("\nif __name__")[0]; exec(src)
print('1. leave the front check out (scribe may choose among several fronts): versions passing the other three, sections out of five')
for cn,cut in CUTS.items():
    c=collections.Counter()
    for s,v in WD.items():
        Z=meas(wn(v),cut); [c.update({ver:1}) for ver in VER if all(judge(Z,ver)[0][1:])]
    print('  ',cn,{' + '.join(k):n for k,n in c.most_common(4)})
print('2. which way are the fronts off? ten commonest, share of 1,500'); 
for s,v in WD.items(): z=[x['f'] for x in meas(wn(v),CUTS['our split'])]; print('  ',s,round(float(np.mean([a[:10].sum() for a in z])),2),'commonest',round(float(np.mean([a[0] for a in z])),2),end=' ')
print(); 
for ver in VER: print('   ',' + '.join(ver),'ten',round(float(RF[ver]['f'][:10].sum()),2),'commonest',round(float(RF[ver]['f'][0]),2),'| endings ten',round(float(RF[ver]['e'][:10].sum()),2))
print('3. does choice among fronts lower the tie? 12 held-out books, up to first vowel + from last vowel, 1/2/3 fronts for each opening at random, then the same number given by the vord before')
hb=[k for k in sorted({k for _,k,_ in D}) if k not in DEV][:12]; r=random.Random(3)
for st in('every word','content words'):
    for h in(1,2,3):
        t=[];f=[];w=[]
        for k in hb:
            z=win(stream(S[k],st)); 
            if not z: continue
            P=[(OP['up to first vowel'](x)+str(r.randrange(h)),EN['from last vowel'](x)) for x in z[0]]; q=four(P); t.append(q['tie']); f.append(q['f'][:10].sum()); w.append(q['wh'])
        print(f'   {st:14s} {h} fronts: tie {np.mean(t):.2f} (SD {np.std(t,ddof=1):.2f}), ten commonest fronts {np.mean(f):.2f}, wholes {np.mean(w):.0f}')
print('4. smallest tie over all books, by version, against the manuscript 0.25-0.54')
for ver in VER: x=sorted(z['tie'] for (a,k,j),z in D.items() if a==ver); print('   ',' + '.join(ver),'least',round(x[0],2),'middle',round(x[len(x)//2],2),'share of books at or under 0.40:',round(np.mean([a<=.40 for a in x]),2))
