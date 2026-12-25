from comp import *
import cv2
def two(im,R,A,B,**k): im=lay(im,R[:,:fold],A,**k); return lay(im,R[:,fold:],B,**k)
im=cv2.imread(S+'desk3.png')
hR=[(985,570),(990,543),(1010,512),(1060,480),(1130,470),(1245,470),(1245,562),(1105,566),(1062,569),(1046,565),(1020,563)]
hL=[(530,440),(610,440),(665,480),(696,520),(696,545),(650,560),(625,560),(590,545),(545,525),(530,510)]
a=im.copy(); im=clean(im,[(466,520),(1097,560),(1117,868),(300,815)],[hR,hL],th=7); im=clean(im,[(1185,566),(1450,590),(1434,818),(1131,776)],th=7)
mk=skin(im,hR)*skin(im,hL)
im=two(im,Wr,[(1108,852),(700,836),(782,545),(1090,568)],[(700,836),(312,803),(476,527),(782,545)],mask=mk)
im=lay(im,Tb,[(1430,806),(1140,770),(1190,571),(1444,593)])
cv2.imwrite(O+'f_desk3.png',im); u=cv2.resize(im,(1920,1080),interpolation=cv2.INTER_LANCZOS4); cv2.imwrite(O+'u_desk3.png',u); cv2.imwrite(O+'u_desk3.jpg',u,[1,93]); cv2.imwrite('/tmp/d3.jpg',u[430:1080],[1,88])
