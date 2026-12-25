"""The stain maps: every stained opening in today's order, all pages turned to the recto view"""
import sys; sys.path.insert(0,'/home/claude/stains/scripts'); from s10_figs import *
from PIL import Image,ImageDraw,ImageFont
import glob
ft=[f for f in glob.glob('/usr/share/fonts/**/*.ttf',recursive=True) if 'DejaVuSans.ttf' in f or 'LiberationSans-Regular' in f][0]
def text(w,lines,sizes,pad=16,bg=(250,247,240)):
    H=sum(int(s*1.4) for s in sizes)+2*pad; im_=Image.new('RGB',(w,H),bg); d=ImageDraw.Draw(im_); y=pad
    for t,s in zip(lines,sizes): d.text((18,y),t,font=ImageFont.truetype(ft,s),fill=(45,35,28)); y+=int(s*1.4)
    return np.array(im_)[:,:,::-1]
def pair(a,b,w,share,x): 
    t=[tile(l,w,share,x) if l in lab else np.full((40,w,3),235,np.uint8) for l in(a,b)]; return row(t)
def leaves(a,b): return [n for n in range(a,b+1) if f'{n}r' in lab and f'{n}v' in lab]
def page(title,sub,le,w,share,x,out):
    R=[]; W=2*w+12
    for a,b in (le if isinstance(le[0],tuple) else zip(le,le[1:])): R.append(pair(f'{a}v',f'{b}r',w,share,x))
    fig=stack([text(W,[title]+sub,[34]+[21]*len(sub))]+R); cv2.imwrite(out,fig,[cv2.IMWRITE_JPEG_QUALITY,84]); print(out,fig.shape)
if __name__=='__main__':
    page('The front stain, folios 5 to 52',['Each row is one opening of the book as bound today: left page, then right page.','Left pages are flipped, so the two should match if they touched when the water came in.','Leaf 12 is lost. Colour contrast is raised and ink is lifted off. Photos: Yale, Beinecke MS 408.'],leaves(5,52),560,.165,(.26,.985),'out/Stain_map_front.jpg')
    page('The back stain, folios 93 to 116',['Each row is one opening of the book as bound today: left page, then right page.','Left pages are flipped, so the two should match if they touched when the water came in.','Openings with fold-outs are left out. Leaves 97, 98, 109 and 110 are lost.','Colour contrast is raised and ink is lifted off. Photos: Yale, Beinecke MS 408.'],[(93,94),(95,96),(96,99),(99,100),(103,104),(104,105),(105,106),(106,107),(107,108),(108,111),(111,112),(112,113),(113,114),(114,115),(115,116)],560,.28,(.10,.82),'out/Stain_map_back.jpg')
    R=[]; w=430; W=3*w+18
    R.append(text(W,['Why the sheets were already nested as they are now','Left: f104, f105, f106. Middle: the other half of the SAME sheet. Right: the page it faces TODAY.','If sheets had lain one after another, left and middle would match. Left and right do.'],[32,21,21]))
    for a,o,n in(('104v','115r','105r'),('105v','114r','106r'),('106v','113r','107r')): R.append(row([tile(a,w,.2,(.1,.82)),tile(o,w,.2,(.1,.82),sub=' same sheet'),tile(n,w,.2,(.1,.82),sub=' faces today')]))
    R.append(text(W,['And from the other end: f115, f114, f113'],[21]))
    for a,o,n in(('115r','104v','114v'),('114r','105v','113v'),('113r','106v','112v')): R.append(row([tile(a,w,.2,(.1,.82)),tile(o,w,.2,(.1,.82),sub=' same sheet'),tile(n,w,.2,(.1,.82),sub=' faces today')]))
    f=stack(R); cv2.imwrite('out/Stain_same_sheet_or_neighbour.jpg',f,[cv2.IMWRITE_JPEG_QUALITY,88]); print(f.shape)
