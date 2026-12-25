"""T143: score a blind answer. usage: python3 s13_score.py "Set 1 letters" "Set 2 letters" [who]"""
import json,sys,csv,os,numpy as np; from scipy.stats import spearmanr
B='/home/claude/stains/'; K=json.load(open(B+'blind/keep/KEY.json')); T=[f'{n}{s}' for n in(103,104,105,106,107,108,111,112,113,114,115) for s in 'rv']; sh=lambda L:[f'{n}{s}' for n in L for s in 'rv']
O={'today, nested':T,'sheets one after another, today\'s order':sh([103,104,115,105,114,106,113,107,112,108,111]),'sheets one after another, order from the text (Layfield and Davis; Greshko)':sh([105,114,104,115,106,113,107,112,108,111,103])}
def rho(a,b): return abs(spearmanr(range(len(a)),[b.index(x) for x in a])[0])
def near(a,b): p={frozenset(q) for q in zip(b,b[1:])}; return sum(frozenset(q) in p for q in zip(a,a[1:]))
def score(ans,key): s=[key[c] for c in ans.upper().replace(',',' ').split()]; assert sorted(s)==sorted(T),'every letter once, please'; return {k:(round(rho(s,o),3),near(s,o)) for k,o in O.items()}
if __name__=='__main__':
    A={'Set_1':sys.argv[1],'Set_2':sys.argv[2]}; s=score(A[K['stain_set']],K['stain']); t=score(A[K['trap_set']],K['trap']); a=s['today, nested'][0]; b=max(v[0] for k,v in s.items() if k!='today, nested'); z=t['today, nested'][0]
    print('STAINS',s); print('TRAP',t['today, nested']); print('HOLDS' if a>=.8 and a-b>=.2 and z<.5 else 'FAILS' if a<.5 or b>a else 'UNDECIDED','| null SD of a correlation on 22 pages .218')
