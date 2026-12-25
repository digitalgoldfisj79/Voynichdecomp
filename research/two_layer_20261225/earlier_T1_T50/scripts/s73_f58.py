"""T10-b: f58r and f58v (Currier language A, hand 3 by the ZL3b headers) against same-size samples of hand 3 recipes (B), hand 1 pharma (A) and hand 1 herbal (A).
Usage: python3 -I s73_f58.py OUTJSON"""
import sys, json, random, statistics as st
OUT = sys.argv[1]
src = open('scripts/s71_by_hand.py').read().split("\nCELLS = ")[0]; sys.argv = ['s71', '/dev/null', '0']; ns = {'__name__': 'H'}; exec(compile(src, 's71_head', 'exec'), ns)
np, arrays, links, gl, parse, joins = (ns[k] for k in ('np', 'arrays', 'links', 'gl', 'parse', 'joins')); PA, hdr = parse('all'); PS, _ = parse('skipped'); rng = random.Random(20270500)
sel = lambda **w: [f for f in PA if all(hdr.get(f, {}).get('$' + k) == v for k, v in w.items())]; nv = lambda pg: sum(1 for ln in pg for w in ln if not w.startswith('?'))
X = ['f58r', 'f58v']; N = sum(nv(PA[f]) for f in X); res = dict(pages=X, vords=N, join=joins(arrays([PS[f] for f in X], gl), 20270501, 200)['join 1'], place_share=links(arrays([PA[f] for f in X], gl), 20270502)['place share']['excess'], place_bits=links(arrays([PA[f] for f in X], gl), 20270503)['place']['excess'])
def by_pages(fs, P):
    fs = fs[:]; rng.shuffle(fs); out = []; n = 0
    for f in fs:
        out.append(P[f]); n += nv(P[f])
        if n >= N: break
    return out
def by_lines(fs, P):
    lines = [ln for f in fs for ln in P[f]]; i = rng.randrange(len(lines)); out = []; n = 0
    while n < N: ln = lines[i % len(lines)]; out.append(ln); n += sum(1 for w in ln if not w.startswith('?')); i += 1
    h = (len(out) + 1) // 2; return [out[:h], out[h:]]
SRC = [('hand 3 recipes (B)', sel(H='3', L='B', I='S'), by_lines), ('hand 1 pharma (A)', sel(H='1', L='A', I='P'), by_pages), ('hand 1 herbal (A)', sel(H='1', L='A', I='H'), by_pages)]; res['samples'] = {}
for nm, fs, draw in SRC:
    J = sorted(joins(arrays(draw(fs, PS), gl), 20270600 + k, 60)['join 1'] for k in range(300)); S = sorted(links(arrays(draw(fs, PA), gl), 20270900 + k, B=60)['place share']['excess'] for k in range(300))
    res['samples'][nm] = dict(join=dict(mean=st.mean(J), sd=st.stdev(J), lo=J[7], hi=J[292], all=J), place_share=dict(mean=st.mean(S), sd=st.stdev(S), lo=S[7], hi=S[292], all=S))
    print(f"{nm:20s} join mean {st.mean(J):.3f} sd {st.stdev(J):.3f} 95% {J[7]:.3f} to {J[292]:.3f} | place share mean {st.mean(S):.3f} sd {st.stdev(S):.3f} 95% {S[7]:.3f} to {S[292]:.3f}", flush=True)
print(f"f58r+f58v: vords {N} | join {res['join']:.3f} | place share {res['place_share']:.3f} | place bits {res['place_bits']:.3f}")
for q, v in (('join', res['join']), ('place_share', res['place_share'])):
    h3 = res['samples']['hand 3 recipes (B)'][q]; a = [res['samples'][k][q] for k in ('hand 1 pharma (A)', 'hand 1 herbal (A)')]; in3 = h3['lo'] <= v <= h3['hi']; inA = [x['lo'] <= v <= x['hi'] for x in a]; overlap = [sum(x['lo'] <= y <= x['hi'] for y in h3['all']) / 300 for x in a]
    read = 'Inconclusive at this power' if max(overlap) > 1 / 3 else 'LIKE HAND 3' if in3 and not any(inA) else 'LIKE LANGUAGE A' if any(inA) and not in3 else 'UNRESOLVED'
    res[q + '_reading'] = dict(inside_hand3=in3, inside_hand1_pharma=inA[0], inside_hand1_herbal=inA[1], share_of_hand3_samples_inside_hand1_ranges=overlap, reading=read); print(q, res[q + '_reading'])
for k in res['samples']:
    for q in ('join', 'place_share'): res['samples'][k][q].pop('all')
json.dump(res, open(OUT, 'w'), indent=1)
