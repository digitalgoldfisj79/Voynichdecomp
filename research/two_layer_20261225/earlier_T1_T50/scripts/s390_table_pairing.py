"""T48: the T47 pairing count on three tables of Paris, BnF, lat. 9335, ff. 139v-140r, read row by row.
Transcription by Claude from a microfilm image: MEDIUM confidence; words as written (9 = the us/con sign, 7 = et, 4 = rum, 3 = the drachm sign or -que/-bus); lengths good to about one letter.
(B) is filled from its rule, not read cell by cell.   Usage: python3 -I s390_table_pairing.py"""
import os, json, random, numpy as np
os.chdir('/home/claude'); rnd = random.Random(20261223)
A_ROWS = """mastix 3 ii ptes iiii ps i ptes iiii ps i
aam 3 i ptes ii ps i ptes ii ps i
balaustie 3 i ps i ptes ii ptes ii ps i
harmel 3 i ptes iiii ps i ptes iiii ps i
ebiaa 3 ii ptes viii ps i ptes viii ps i
euforbii 3 i ptes viii ps i ptes viii ps i
nigelle 3 ii ptes viii ps i ptes viii ps i
nasturtii 3 i ptes viii ps i ptes viii ps i
mellis 3 c ptes cc ptes i ptes cc ptes l"""
SIGNS = ['aquari9', 'pisces', 'aries', 'taurus', 'gemini', 'cancer', 'leo', 'virgo', 'libra', 'scorpio', 'sagittari9', 'capcorn9']
C_ROWS = """vocatio muli | rumor leticie | gratus q no nocebit | labor 7 pena
rudibilitas asini | res 9tristans | gaudiu qd no expectat | pmutatio uestium
hinnibilitus equi | tumultus | ppiquitas uolutatis | tristicia sup morte
ululatus canis | mors nobil | inuetio qsiti | reditio alicui9 rei
strepitus porte | panni qui offerut | iter uelox | mors uiri loginqui
extictio lumis sn ca | honor | aduetus absetis | infidelitas ppiquo4
fractura uasis sn ca | sermo falsus | coiugiu qd accidet | depositio ordinati
adhustio pani | estimatio c falsitate | destructio loci | inuetio i occulto
saltus oculi | census qui ingredit | acquisitio animal | inquisitio q erit sn ueritate
saltus auris | angustia q accidet ppib3 | adhustio aut casus | epistola ueniet
saltus man9 | cesus cu diminutoe | pfidia mali | mulier moriet
saltus oris | falsitas 7 agustia | pditio alicui9 rei | mulier pariet femina
glutinitas gutt | motus cu equis | caue te a latronib3 | sino q inquietab te
bestia i panere | fletus 9sumabit | serua te ipm | ppatus
obuiatio porci | introit sup regem | obuiatio amici | libatio de panno
obuiatio lepois | pmutatio possibilis | uet9 destruet regione | pacta sut accidet
casus sn ca | occupatio ptis | tumult9 i regioe | pditio addesidiu
queneitia sermois | uisitatio ppinqua | uisitatio ppinquo4 | sino aie c estimatioe
uociferatio i nocte | hyems prima | auditus de infecto | carcer sn peccato
ira absq3 causa | malu i domo | agitatio cu dilecto | caue captiuitate
duo sternuta | increpatio amici | iuse ipo fometatio | obuiato canis
sternutu unu | comissio peccati | reditio ab itinere | pueniet ad domu tua
fletus ifatis sn ca | inuidia potestatis | filia egrediet | comissio mulieris
spsio uasis sn ca | animal decollabit | introitus orti | potestas deponet
sibilus ignis | acquisitio noua | potus uini | accusatio de peccato
auguriato auis | sutura pani | mors i matutinali hora | caue sup eleuatione"""
T = {'A medicines, f. 139v (words)': [r.split() for r in A_ROWS.split('\n')],
     'A medicines, f. 139v (cells as units)': [[r.split()[0], ''.join(r.split()[1:3])] + [''.join(r.split()[k:k + 2]) for k in (3, 5, 7, 9)] for r in A_ROWS.split('\n')],
     'B signs by day and month, f. 140r (from its rule)': [[SIGNS[(i + j) % 12] for j in range(12)] for i in range(12)],
     'C omens, f. 140r (row by row)': [r.replace('|', ' ').split() for r in C_ROWS.split('\n')]}
cols = [[c.split() for c in r.split('|')] for r in C_ROWS.split('\n')]; T['C omens, read down the columns (each cell a line)'] = [cols[i][j] for j in range(4) for i in range(len(cols))]
T['C omens, outcome cells only (each cell a line, row by row)'] = [cols[i][j] for i in range(len(cols)) for j in (1, 2, 3)]
lag1 = lambda x: float(np.corrcoef(np.asarray(x[:-1], float), np.asarray(x[1:], float))[0, 1]); out = {}
for name, rows in T.items():
    L = [[len(w) for w in r] for r in rows]; flat = [x for r in L for x in r]; base = lag1(flat)
    full = [lag1(rnd.sample(flat, len(flat))) for _ in range(2000)]; ins = [lag1([x for r in L for x in rnd.sample(r, len(r))]) for _ in range(500)]
    big = [r for r in L if len(r) >= 2]; lm = float(np.std([np.mean(r) for r in big])); ex = [float(np.std([np.mean(rnd.sample(flat, len(r))) for r in big])) for _ in range(500)]
    out[name] = dict(words=len(flat), rows=len(L), mean_length=float(np.mean(flat)), as_written=base, full_shuffle_sd=float(np.std(full, ddof=1)), z_against_full_shuffle=(base - float(np.mean(full))) / float(np.std(full, ddof=1)), inside_row_shuffle=float(np.mean(ins)), inside_row_sd=float(np.std(ins, ddof=1)),
                     sd_row_means=lm, sd_if_random=float(np.mean(ex)), sd_ratio=lm / float(np.mean(ex)), first_word_mean=float(np.mean([r[0] for r in L])), other_words_mean=float(np.mean([x for r in L for x in r[1:]])))
    o = out[name]; print(f"{name[:58]:58s} n {o['words']:3d} rows {o['rows']:3d} | as written {o['as_written']:+.3f} (shuffle SD {o['full_shuffle_sd']:.3f}, z {o['z_against_full_shuffle']:+.1f}) | inside-row shuffle {o['inside_row_shuffle']:+.3f} (SD {o['inside_row_sd']:.3f}) | row means SD/random {o['sd_ratio']:.2f} | first word {o['first_word_mean']:.1f} against {o['other_words_mean']:.1f}")
json.dump(dict(results=out, transcription={k: [' '.join(r) for r in v] for k, v in T.items() if k.startswith(('A medicines, f. 139v (words)', 'C omens, f. 140r'))}), open('work/T48/table_pairing.json', 'w'), indent=1)
