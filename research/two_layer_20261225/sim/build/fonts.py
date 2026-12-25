"""two small fonts from the film's own pen strokes: the script (ligatures for ch sh ckh cth cph cfh) and the German bookhand"""
import sys,numpy as np,base64; sys.path.insert(0,'/home/claude/film/engine'); import pen,goth
from shapely.geometry import Polygon,LineString,MultiPoint; from shapely.ops import unary_union; from shapely.geometry.polygon import orient
from fontTools.fontBuilder import FontBuilder; from fontTools.pens.ttGlyphPen import TTGlyphPen; from fontTools.feaLib.builder import addOpenTypeFeaturesFromString
def ink(paths,w,ang,rnd,sx=1.):
    t=np.radians(ang); n=np.array([np.cos(t),np.sin(t)])*w/2*(1-rnd*.55); g=[]
    for p in paths:
        q=pen.smooth(p,8)*[sx,1]
        for a,b in zip(q[:-1],q[1:]):
            if np.hypot(*(b-a))>1e-6: g.append(MultiPoint([a-n,a+n,b+n,b-n]).convex_hull)
        g.append(LineString(q).buffer(w*rnd/2,8))
    return unary_union(g).simplify(.006)
def build(fam,glyphs,scale,asc,desc,fea,out,cmap):
    names=['.notdef','space']+list(glyphs); fb=FontBuilder(1000,isTTF=True); fb.setupGlyphOrder(names); fb.setupCharacterMap(cmap); gl={}; met={}
    for k in names:
        p=TTGlyphPen(None); adv=300
        if k in glyphs:
            G,adv=glyphs[k]; adv=int(adv*scale)
            for poly in (G.geoms if G.geom_type=='MultiPolygon' else [G]):
                for i,r in enumerate([poly.exterior]+list(poly.interiors)):
                    c=list(orient(Polygon(r),-1 if i==0 else 1).exterior.coords)[:-1]; c=[(round(x*scale),round(y*scale)) for x,y in c]; c=[v for j,v in enumerate(c) if v!=c[j-1]]
                    if len(c)<3: continue
                    p.moveTo(c[0]); [p.lineTo(v) for v in c[1:]]; p.closePath()
        gl[k]=p.glyph(); met[k]=adv
    fb.setupGlyf(gl); t=fb.font['glyf']; fb.setupHorizontalMetrics({k:(met[k],getattr(t[k],'xMin',0) or 0) for k in names}); fb.setupHorizontalHeader(ascent=asc,descent=desc); fb.setupNameTable(dict(familyName=fam,styleName='Regular')); fb.setupOS2(sTypoAscender=asc,sTypoDescender=desc,usWinAscent=asc,usWinDescent=-desc,sxHeight=int(scale)); fb.setupPost()
    if fea: addOpenTypeFeaturesFromString(fb.font,fea)
    fb.font.flavor='woff2'; fb.font.save(out); print(out,len(names),'glyphs',len(open(out,'rb').read())//1024,'KB')
g={}; low=dict(e='e',a='a',i='i',n='n',r='r',s='s',d='d',y='y',o='o',q='q',l='l',m='m',g='g',k='k',t='t',p='p',f='f')
for k,(st,adv) in pen.G.items(): g['v_'+k]=(ink(st,.19,40,.45,1.10),adv*1.10+(.12 if k[0] in 'ktpf' else .09))
g['v_c']=(ink([[(.40,.78),(.18,.72),(.10,.36),(.26,.05),(.54,.12)]],.17,40,.45,1.1),.66); g['v_h']=(ink([[(.0,.86),(.36,.88),(.62,.84)],[(.36,.86),(.18,.62),(.18,.26),(.34,.04),(.62,.14)]],.17,40,.45,1.1),.80)
g['v_x']=(ink([[(.0,.0),(.3,.5),(.62,1.0)],[(.0,.95),(.3,.5),(.62,.05)]],.17,40,.45,1.1),.75)
cm={32:'space',**{ord(c):'v_'+c for c in 'eainrsdyoqlmgktpfchx'}}
build('Vhand',g,400,1180,-560,'feature liga { '+' '.join(f'sub v_c v_{x} v_h by v_c{x}h;' for x in 'ktpf')+' sub v_c v_h by v_ch; sub v_s v_h by v_sh; } liga;','vhand.woff2',cm)
b={}; nm={'S':'longs',',':'comma','.':'period'}
for k,(st,adv) in goth.L.items(): b[nm.get(k,'g_'+k)]=(ink(st,.17,40,.30),adv+.06)
for k,base,dx in (('adieresis','a',.10),('odieresis','o',.12),('udieresis','u',.14)): st,adv=goth.L[base]; b[k]=(ink(list(st)+[[(dx+.04,1.22),(dx+.12,1.32)],[(dx+.30,1.22),(dx+.38,1.32)]],.17,40,.3),adv+.06)
st,adv=goth.L['S']; z,za=goth.L['z']; b['germandbls']=(ink(list(st)+[[(x+adv+.02,y) for x,y in p] for p in z],.17,40,.3),adv+za+.08)
b['g_x']=(ink([[(.02,.94),(.30,.50),(.58,.06)],[(.56,.94),(.30,.50),(.02,.06)]],.17,40,.3),.68)
cm={32:'space',44:'comma',46:'period',0x17f:'longs',228:'adieresis',246:'odieresis',252:'udieresis',223:'germandbls',**{c:'g_'+chr(c) for c in range(97,123) if 'g_'+chr(c) in b}}; print('missing letters',[chr(c) for c in range(97,123) if 'g_'+chr(c) not in b])
build('Bookhand',b,470,900,-300,'','bookhand.woff2',cm)
