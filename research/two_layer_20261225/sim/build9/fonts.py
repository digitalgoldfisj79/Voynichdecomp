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
RARE={'c': ([[(0.4, 0.78), (0.18, 0.72), (0.1, 0.36), (0.26, 0.05), (0.54, 0.12)]], 0.6), 'h': ([[(0.0, 0.86), (0.36, 0.88), (0.62, 0.84)], [(0.36, 0.86), (0.18, 0.62), (0.18, 0.26), (0.34, 0.04), (0.62, 0.14)]], 0.66), 'z': ([[(0.06, 0.9), (0.34, 0.94), (0.6, 0.9)], [(0.6, 0.9), (0.36, 0.5), (0.08, 0.06)], [(0.08, 0.06), (0.36, 0.02), (0.64, 0.08)]], 0.72), 'v': ([[(0.04, 0.92), (0.18, 0.5), (0.32, 0.04)], [(0.32, 0.04), (0.48, 0.5), (0.62, 0.94)]], 0.7), 'u': ([[(0.08, 0.92), (0.08, 0.4), (0.24, 0.04), (0.48, 0.16), (0.56, 0.6), (0.56, 0.92)], [(0.56, 0.6), (0.6, 0.14), (0.78, 0.1)]], 0.84), 'b': ([[(0.12, 1.6), (0.12, 0.9), (0.12, 0.1)], [(0.12, 0.2), (0.36, 0.02), (0.6, 0.28), (0.56, 0.74), (0.34, 0.92), (0.12, 0.7)]], 0.72), 'j': ([[(0.34, 0.92), (0.36, 0.3), (0.3, -0.4), (0.06, -0.62), (-0.12, -0.44)], [(0.28, 1.26), (0.38, 1.36)]], 0.52), 'x': ([[(0.0, 0.0), (0.3, 0.5), (0.62, 1.0)], [(0.0, 0.95), (0.3, 0.5), (0.62, 0.05)]], 0.7)}   # rare signs, drawn as plain letters, not traced
for k,(st,adv) in RARE.items(): g['v_'+k]=(ink(st,.19,40,.45,1.10),adv*1.10+.09)
cm={32:'space',**{ord(c):'v_'+c for c in 'eainrsdyoqlmgktpfchxzvubj'}}
build('Vhand',g,400,1180,-560,'feature liga { '+' '.join(f'sub v_c v_{x} v_h by v_c{x}h;' for x in 'ktpf')+' sub v_c v_h by v_ch; sub v_s v_h by v_sh; } liga;','vhand.woff2',cm)
b={}; nm={'S':'longs',',':'comma','.':'period'}
for k,(st,adv) in goth.L.items(): b[nm.get(k,'g_'+k)]=(ink(st,.17,40,.30),adv+.06)
for k,base,dx in (('adieresis','a',.10),('odieresis','o',.12),('udieresis','u',.14)): st,adv=goth.L[base]; b[k]=(ink(list(st)+[[(dx+.04,1.22),(dx+.12,1.32)],[(dx+.30,1.22),(dx+.38,1.32)]],.17,40,.3),adv+.06)
st,adv=goth.L['S']; z,za=goth.L['z']; b['germandbls']=(ink(list(st)+[[(x+adv+.02,y) for x,y in p] for p in z],.17,40,.3),adv+za+.08)
b['g_x']=(ink([[(.02,.94),(.30,.50),(.58,.06)],[(.56,.94),(.30,.50),(.02,.06)]],.17,40,.3),.68)
cm={32:'space',44:'comma',46:'period',0x17f:'longs',228:'adieresis',246:'odieresis',252:'udieresis',223:'germandbls',**{c:'g_'+chr(c) for c in range(97,123) if 'g_'+chr(c) in b}}; print('missing letters',[chr(c) for c in range(97,123) if 'g_'+chr(c) not in b])
build('Bookhand',b,470,900,-300,'','bookhand.woff2',cm)
