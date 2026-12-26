from h07_dice import *; import kp6, pickle, sys
st=sources(); h=V.H[0]
if __name__=='__main__':
    mk=lambda **k:{s:kp6.Sec(s,st,h,**k) for s in st}
    Ys={'true shares, by section':mk(cells=0),'six cells, by section':mk(cells=6),'six cells, 24 rows 24 places':mk(cells=6,rows=26,places=24),'six cells, 50 rows 54 places':mk(cells=6,rows=50,places=54)}
    B=panel5('h08',Ys); pickle.dump(Ys,open('/home/claude/gen2/work/h08_cards.pkl','wb'))
    Y=Ys['six cells, by section']['herbalA']; [print(m,{p:Y.F[p][m] for p in 'Lyn'}) for m in Y.rows[:5]]; print({i:Y.G['bare'][i] for i in range(6)}); print(' / '.join(' '.join(l) for l in B['six cells, by section'][0][0][sorted(h)[10]][:5]))
