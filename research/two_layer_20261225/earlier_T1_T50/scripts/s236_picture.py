"""T34: pictures of pen dips at the pairs that carry the result.   Usage: python3 s236_picture.py sheet | final"""
import sys; MODEP = sys.argv[1]; exec(compile(open('/home/claude/scripts/s224_dip_bounds.py').read().rsplit("if __name__ ==", 1)[0], 's224', 'exec'), globals()); import cv2
X = load4(); by = {x['id']: x for x in X}; at = {(x['pg'], x['line'], x['i']): x['id'] for x in X}; M = {int(r['id']): r for r in csv.DictReader(open('work/T14_manifest_blind.csv'))}; key = dict(map(tuple, json.load(open('work/T34/eye_nq_key.json')))); nq = {int(k): v for k, v in json.load(open('work/T34/labels_nq.json')).items()}; Y = labels(); im = {}
def crop(i, H=64, W=900):
    """the space i with a vord more on each side; ink left as photographed"""
    x = by[i]; a = at.get((x['pg'], x['line'], x['i'] - 1), i); b = at.get((x['pg'], x['line'], x['i'] + 1), i); g = lambda j, k: float(M[j][k]); s = M[i]['service']; im.setdefault(s, cv2.imread(f'ext3/yale_1700/{s}.jpg')); x0, x1 = min(g(a, 'lx0'), g(i, 'lx0')) - 4, max(g(b, 'rx1'), g(i, 'rx1')) + 4; ys = [g(j, k) for j in (a, i, b) for k in ('ly0', 'ry0')] + [g(j, k) for j in (a, i, b) for k in ('ly1', 'ry1')]; y0, y1 = min(ys) - 4, max(ys) + 4; c = im[s][max(0, int(y0)):int(y1), max(0, int(x0)):int(x1)]; m = (g(i, 'lx1') + g(i, 'rx0')) / 2 - max(0, int(x0)); return c, m, (by[a]['L'] if a != i else None, x['L'], x['R'], by[b]['R'] if b != i else None)
if MODEP == 'sheet':
    A = [i for i, v in nq.items() if v == 2 and key.get(i) == 1 and i in by]; B = [i for i, v in Y.items() if v == 2 and i in by and by[i]['L'][-1] == 'y' and by[i]['R'][0] == 'o']; pd, _ = dipodds(np.array([x['J'] for x in X])); P = dict(zip([x['id'] for x in X], pd)); B += [x['id'] for x in sorted(X, key=lambda x: -P[x['id']]) if x['L'][-1] == 'y' and x['R'][0] == 'o' and x['id'] not in B][:12]; print(len(A), 'n|q', len(B), 'y|o'); rows = []
    for n, i in enumerate(A + B):
        c, m, w = crop(i); up = min(3.0, 1100 / c.shape[1], 130 / c.shape[0]); c = cv2.resize(c, None, fx=up, fy=up, interpolation=cv2.INTER_CUBIC); box = np.full((170, 1180, 3), 255, np.uint8); box[34:34 + c.shape[0], 5:5 + c.shape[1]] = c; cv2.putText(box, f"{n + 1}: {by[i]['pg']} line {by[i]['line']}  {' '.join(''.join(z) if z else '-' for z in w)}", (6, 24), cv2.FONT_HERSHEY_SIMPLEX, .7, (0, 0, 180), 2); cv2.line(box, (int(5 + m * up), 26), (int(5 + m * up), 36), (0, 0, 220), 3); rows.append(box); print(n + 1, i, by[i]['pg'], by[i]['line'], w, round(float(P[i]), 2))
    for k in range(0, len(rows), 20): q = rows[k:k + 20]; q += [np.full((170, 1180, 3), 255, np.uint8)] * (len(q) % 2); cv2.imwrite(f'work/T34/pic_sheet_{k // 20}.png', np.vstack([np.hstack(q[a:a + 2]) for a in range(0, len(q), 2)]))
if MODEP == 'final':
    from PIL import Image, ImageDraw, ImageFont
    q = json.load(open('work/T34/q_or_all.json')); pc = lambda a: f'{100 * a:.0f}%'; n1, y1 = q['qo share after -n'], q['qo share after -y']          # [dip, no dip, narrowest, widest], each [share, SE, n]
    font = lambda s, b=False: ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans' + ('-Bold' if b else '') + '.ttf', s); W = 1080; out = Image.new('RGB', (W, 3000), 'white'); d = ImageDraw.Draw(out); y = 26
    def text(s, size, b=False, col='#1a1a1a', gap=10):
        global y
        line = ''; f = font(size, b)
        for w in s.split() + [None]:
            if w is None or d.textlength(line + ' ' + w, font=f) > W - 56: d.text((28, y), line, font=f, fill=col); y += int(size * 1.32); line = w or ''
            else: line = (line + ' ' + w).strip()
        y += gap
    text('Where the pen was re-inked, q- follows the ending before it much less', 34, True, gap=14)
    for head, ids in ((f'After -n he normally writes o-. After a fresh dip he writes qo- more often: {pc(n1[1][0])} becomes {pc(n1[0][0])}', (10090, 18456, 4604)), (f'After -y he normally writes qo-. After a fresh dip he writes plain o- more often: {pc(1 - y1[1][0])} becomes {pc(1 - y1[0][0])}', (1398, 9794, 2252))):
        y += 10; text(head, 27, True, col='#7a1f1f', gap=8)
        for i in ids:
            c, m, w = crop(i); up = min(3.0, (W - 56) / c.shape[1], 170 / c.shape[0]); c = cv2.resize(c, None, fx=up, fy=up, interpolation=cv2.INTER_CUBIC); a, b, cc, dd = [''.join(z) if z else '' for z in w]; d.text((28, y), f"{by[i]['pg']}, line {by[i]['line']}:  {a} {b}  |  {cc} {dd}".replace(':   ', ':  '), font=font(25), fill='#1a1a1a'); y += 38; xm = 28 + int(m * up); d.polygon([(xm - 11, y), (xm + 11, y), (xm, y + 17)], fill='#c81e1e'); y += 20; out.paste(Image.fromarray(c[:, :, ::-1]), (28, y)); y += c.shape[0] + 22
    text('Red mark: the dip, as measured. Six clear examples picked by me; the percentages come from all the places (counting only vords that start with o- or qo-). Photographs: Beinecke Library, Yale, MS 408.', 21, col='#555555', gap=16); out.crop((0, 0, W, y)).save('out/pen_dip/pen_dips_examples.png'); print('saved', y)
