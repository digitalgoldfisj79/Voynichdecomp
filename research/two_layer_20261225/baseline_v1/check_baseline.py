"""Compare a fresh run of the baseline with SCORECARD.csv. Run after reproduce.sh; prints every 25-check value and the five figures, and SAME or DIFFERENT."""
import csv,json,sys,os
R=sys.argv[1]; H=os.path.dirname(os.path.abspath(__file__)); S=list(csv.reader(open(R+'/sim/test/T124_rule_check.csv'))); hd=S[0]; i=hd.index('S')
card={r[1]:r for r in csv.reader(open(H+'/SCORECARD.csv')) if r[0]=='25 checks of the Super Grammar'}; bad=0
for r in S[1:]:
    k=r[0].strip('"'); a=float(r[i]); b=float(card[k][3]); ok=abs(a-b)<6e-5; bad+=not ok; print(f"{k:50s} now {a:.4f} card {b:.4f} {'SAME' if ok else 'DIFFERENT'}")
f=json.load(open(R+'/five.json')); card5=[r for r in csv.reader(open(H+'/SCORECARD.csv')) if r[0]=='five figures, whole book']
for (m,s),r in zip(f,card5): ok=abs(m-float(r[3]))<6e-5; bad+=not ok; print(f"{r[1]:50s} now {m:.4f} card {float(r[3]):.4f} {'SAME' if ok else 'DIFFERENT'}")
print('ALL SAME' if not bad else f'{bad} DIFFERENT')
