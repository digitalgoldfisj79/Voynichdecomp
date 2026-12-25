"""Expand Georgenberg diplomatic abbreviations to working Latin (cipher-clerk view). Imported by k1_engine."""
import re, unicodedata
WHOLE = {'q̄':'que','q̄n':'quando','q̄d':'quod','q̄s':'quos','cu̅':'cum','cū':'cum','eiꝰ':'eius','dr̄':'dicitur','hꝫ':'habet',
 'sꝫ':'sed','nō':'non','sūt':'sunt','i':'in','ī':'in','ē':'est','vl':'vel',"vl'":'vel','sup':'super','g\'du':'gradu','p\'o':'primo',
 "p'mo":'primo','ꝯfert':'confert','ꝓpe':'prope','tm̄':'tantum','ip̄m':'ipsum','⁊':'et','ꝛc':'etc','ꝫ':'et','dicūt':'dicunt',
 "v'tꝰ":'virtus','oīa':'omnia','scd̄m':'secundum','scd̄i':'secundi','hn̄t':'habent','hr̄e':'habere','mō':'modo','tūc':'tunc',
 'q̄ntitas':'quantitas','aq̄':'aqua','q̄dē':'quidem','spēs':'species','vn̄':'unde','d\'':'de','ꝓpt':'propter',"ꝓpt'":'propter','ꝯt':'contra',"ꝯt'":'contra',"bibi'":'bibitur','huida':'humida','sq̄nācie':'squinancie','ptu':'partu'}
MAC = {'ā':'a','ē':'e','ī':'i','ō':'o','ū':'u','n̄':'n','m̄':'m','r̄':'r','p̄':'p','q̄':'q','d̄':'d','t̄':'t','c̄':'c','x̄':'x'}
def norm(w):
    w = w.lower().strip("·.,;:")
    if w in WHOLE: return WHOLE[w]
    w = w.replace('u̅', 'um').replace('ꝝ', 'rum').replace('ꝰ', 'us').replace('t̃', 'tur').replace('ꝓ', 'pro').replace('ꝑ', 'per')
    w = re.sub(r'qꝫ', 'que', w); w = w.replace('bꝫ', 'bus').replace('ꝫ', 'bus')
    w = re.sub(r'^ꝯ', 'con', w); w = w.replace('ꝯ', 'is')
    w = w.replace("'", 'er').replace('’', 'er')
    out = ''
    for i, ch in enumerate(w):
        if ch in MAC: out += MAC[ch] + ('m' if i == len(w) - 1 else 'n')
        else: out += ch
    out = unicodedata.normalize('NFD', out)
    out = ''.join(c for c in out if unicodedata.category(c) != 'Mn')
    out = out.replace('j', 'i').replace('y', 'i').replace('w', 'u')
    return re.sub(r'[^a-z]', '', out)
