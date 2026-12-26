"""T144: the same six passages in Baseline v1, by its printed rules, own dice (seed 5); read back by its own reader. Then the two reader prompts."""
import json,re,random,sys,collections; sys.path.insert(0,'/home/claude/gen2/scripts'); B='/home/claude/fresh_20261223/'; g={}; exec(open(B+'scripts/t130_scribe.py').read(),g); O=json.load(open('/home/claude/gen2/work/unseen_out.json')); R=random.Random(5); d6=lambda *_:(R.randint(1,6),R.randint(1,6)); tot=0
for p in O:
    s=p['sheet']; T=json.load(open(B+f'work/t130_print_{s}.json')); gr=T['groups'][0]; W=T['words'][gr] if isinstance(T['words'],dict) else T['words']; W=[w if isinstance(w,str) else w[0] for w in W]; st=T['strip']; e_of=dict(zip(W,st))
    un=[p_ for p_ in json.load(open('/home/claude/gen2/work/unseen.json')) if p_['book']==p['book']][0]['tokens']; notes=[e_of[l] for l,q,r in un if l in e_of and q.startswith(('N','VV','ADJ'))]
    n=12
    while True:
        L=[(y==0,9) for y in range(n)]; out,nx=g['page'](T,L,notes,d6,lambda k:R.randint(1,6)<=4)
        if nx==len(notes): break
        n+=6
    back=g['readback'](T,out); w_of={e:w for w,e in e_of.items()}; k=0
    got=[w_of[x] for x in back]; assert got==[w_of[x] for x in notes]
    y=0; c=0
    for y,l in enumerate(out):      # cut off the lines after the last note
        c+=len(g['readback'](T,[l]))
        if c>=len(back): break
    p['v1']=out[:y+1]; p['v1read']=got; tot+=sum(map(len,p['v1'])); print(p['book'],s,'vords',sum(map(len,p['v1'])),'notes',len(got),' '.join(got)); print('   ',' / '.join(' '.join(l) for l in p['v1'][:2]))
json.dump(O,open('/home/claude/gen2/work/unseen_out.json','w'),ensure_ascii=False); print('vords in all: Baseline v1',tot,'| Kinds and Places',sum(sum(map(len,p['kp'])) for p in O))
import kp
sound=kp.CHEAR; rn={'e':'e/i/ei','a':'a','o':'o/u'}; cn={'':'open (no consonant after)','n':'n/m','r':'r','l':'l','s':'s/z/sch/ch/f','t':'t/d/k/g/b/p'}
def show(r):
    o=[]
    for k,h,m in r:
        if k=='syllable': a,b=m.split('|'); m='{'+sound[a].replace(' ','')+'-'+rn[b[0]].replace('/','|')+('-'+cn[b[1:]] if b[1:] else '')+'}'
        o.append((f'[{h}] ' if h else '')+m)
    return ' , '.join(o)
ask="""The notes were made from six stretches of about 120 words each, taken at random from six different German books of the 14th to early 16th century. Each stretch may begin and end in mid sentence. You do not have the books and must not try to identify or recall them; work from the notes alone.

For EACH of the six passages write what the passage said, as a list of short separate facts in plain English: things named, quantities with what they measure, actions with their objects, relations (in, of, with, for, if/when, not, before/after). After each fact put a confidence: sure / likely / guess. Give only facts the notes support; do not pad and do not invent. If the notes do not allow a fact, leave it out.
Output only lines of the form  PASSAGE|fact|confidence"""
A="""You are the reader of a set of notes written in a shorthand. The signs have already been turned back into words with the shorthand's own word list, exactly, by a mechanical lookup; the sense is left to you. You read Early New High German.

How this shorthand works:
- German words (dictionary form) stand for listed words, in the order of the text.
- [and] [in] [of] [for] [if] [not] [or] before a word is the small word that stood before it: [in] also covers on, at, to, under; [of] also from, out of; [for] also against, before, so that; [if] also when, then, after that, until, as.
- {first sound - vowel - what follows} is one spelled syllable of a word that is not on the list. A word has at most its first two syllables, so one or two such groups in a row are one word (a name, a thing, an ingredient, a part of the body, an ailment). The sounds are rough: d/t, b/p, s/z, k/c are not told apart. A long word is cut after two syllables, and a prefix like ge-, be-, ver- may be missing. A single letter of the alphabet is spelled as one group.
- Numbers are exact. Articles, pronouns and most rarer verbs and adjectives are left out.

"""+ask+"\n\n"+'\n\n'.join(f"PASSAGE {i+1}: {show(p['read'])}" for i,p in enumerate(O))
Z="""You are the reader of a set of notes written in a shorthand. The signs have already been turned back into words with the shorthand's own word list, exactly, by a mechanical lookup; the sense is left to you. You read Early New High German.

How this shorthand works:
- German words (dictionary form) stand for listed words, in the order of the text. The list has 60 words. Everything that is not on the list is left out: small words, numbers, names, other nouns, verbs and adjectives.

"""+ask+"\n\n"+'\n\n'.join(f"PASSAGE {i+1}: {' , '.join(p['v1read'])}" for i,p in enumerate(O))
open('/home/claude/gen2/work/prompt_kp.txt','w').write(A); open('/home/claude/gen2/work/prompt_v1.txt','w').write(Z); print(A[A.index('PASSAGE 1:'):]); print('=====');print(Z[Z.index('PASSAGE 1:'):])
