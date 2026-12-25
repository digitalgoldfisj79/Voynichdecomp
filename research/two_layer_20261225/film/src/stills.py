from comp import *
import pen,json
def two(im,R,A,B,inset=.0,**k):
    """A = quad of the left leaf, B = of the right, both TL TR BR BL as the sheet is read"""
    im=lay(im,R[:,:fold],A,**k); return lay(im,R[:,fold:],B,**k)
out={}
# over the shoulder: blank, then with the drawing only, then with text (three states)
im=cv2.imread(S+'over.png'); A=[(441,296),(777,297),(753,734),(343,717)]; B=[(777,297),(1129,300),(1130,746),(753,734)]
im=lay(im,Bk[:,:1450],[(366,64),(499,58),(543,215),(402,236)],blur=.35); im=lay(im,Bk[:,1450:],[(499,58),(611,42),(686,203),(543,215)],blur=.35); im=lay(im,Tb,[(1172,206),(1424,215),(1427,562),(1157,553)])
cv2.imwrite(O+'f_over.png',two(im,Bl,A,B)); cv2.imwrite(O+'f_over_full.png',two(im,Wr,A,B))
# finished at the desk
im=cv2.imread(S+'desk2.png'); hand=[(985,560),(990,543),(1010,516),(1060,486),(1130,470),(1245,495),(1245,570),(1062,569),(1046,565)]; im=clean(im,[(466,512),(1105,560),(1125,900),(297,815)],[hand]); im=clean(im,[(1185,562),(1452,588),(1434,818),(1129,780)])
mk=skin(im,hand); im=two(im,Wr,[(1113,864),(701,839),(782,541),(1093,569)],[(701,839),(308,805),(470,520),(782,541)],mask=mk); im=lay(im,Tb,[(1429,808),(1138,774),(1190,569),(1445,593)]); cv2.imwrite(O+'f_desk.png',im)
# hand-over
im=cv2.imread(S+'hand_over.png'); hs=[[(420,268),(499,274),(508,292),(506,308),(490,314),(482,335),(458,352),(420,372)],[(830,240),(930,240),(925,284),(898,300),(872,292),(830,285)],[(925,345),(1020,345),(1020,450),(960,440),(940,400)],[(925,640),(960,622),(1010,622),(1010,700),(925,700)]]; im=clean(im,[(500,296),(934,276),(990,652),(460,680)],hs,er=13); im=clean(im,[(480,322),(513,322),(507,408),(478,410)],[hs[0]],th=6,er=1)
mk=skin(im,hs[0])*skin(im,hs[1])*skin(im,hs[2])*skin(im,hs[3]); im=two(im,Wr,[(508,302),(711,299),(724,667),(468,671)],[(711,299),(928,283),(982,646),(724,667)],mask=mk); cv2.imwrite(O+'f_hand.png',im)
# the room
im=cv2.imread(S+'room2.png'); hs=[[(985,600),(1070,600),(1070,694),(1050,690),(1010,690),(985,680)],[(1090,704),(1120,684),(1150,672),(1165,625),(1290,625),(1290,706),(1180,703)]]; im=clean(im,[(939,664),(1234,701),(1174,801),(853,765)],hs,th=7,k=9,er=6); im=clean(im,[(1229,737),(1373,752),(1339,859),(1170,837)],th=7,k=9,er=6)
mk=skin(im,hs[0])*skin(im,hs[1]); im=two(im,Wr,[(1169,796),(1019,778),(1082,684),(1228,704)],[(1019,778),(861,762),(942,668),(1082,684)],mask=mk); im=lay(im,Tb,[(1334,853),(1177,833),(1233,741),(1367,756)]); cv2.imwrite(O+'f_room.png',im)
# stars and baths: his text runs round the ring as far as the pen
im=cv2.imread(S+'others2.png'); im=clean(im,[(920,630),(1122,650),(1090,862),(832,834)],th=7,k=9,er=6); im=clean(im,[(1362,414),(1488,420),(1469,533),(1342,526)],th=6,k=7,er=5); im=lay(im,Tb,[(1085,854),(840,828),(923,636),(1115,655)]); im=lay(im,Tb,[(1464,528),(1347,521),(1366,419),(1483,424)])
D=json.load(open('/home/claude/fresh_20261223/work/t116_demo.json')); ws=[w for l in D['sky']['out'] for w in l]; rng=np.random.default_rng(4); m=np.zeros((864*4,1536*4),np.uint8); c=np.array([543.,716.]); r=np.array([206.,110.]); xh=.050; t=np.radians(52); end=np.radians(228); th=np.linspace(0,2*np.pi,7200)
for w in ws*3:
    SS,W=pen.word(w,rng); d=W*xh/1.10
    if t+d>end: break
    for q in SS:
        a=t+q[:,0]*xh/1.10; R=1.065+q[:,1]*xh; p=np.c_[c[0]+r[0]*R*np.cos(a),c[1]+r[1]*R*np.sin(a)]*4; pen.draw(m,p,4.6,38,.8)
    t+=d+.034
m=cv2.resize(m,(1536,864),interpolation=cv2.INTER_AREA).astype(np.float32)/255; mk=skin(im,[(250,500),(425,500),(430,590),(424,634),(400,615),(350,610),(290,600)]); m*=mk
im=np.clip(im*(1-(m*.9)[...,None]*(1-np.array([.26,.35,.46],np.float32))),0,255).astype(np.uint8); cv2.imwrite(O+'f_others.png',im)
