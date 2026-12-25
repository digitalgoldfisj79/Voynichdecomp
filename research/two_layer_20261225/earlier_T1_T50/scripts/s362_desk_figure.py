"""T45 figure: how close each build comes to the held-out half of the manuscript, row by row (build / manuscript; 1.0 = the manuscript). Static image, light surface; first three default series colours."""
import json, os, statistics as st
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
os.chdir('/home/claude'); S = {n: json.load(open(f'work/T41/summary_{f}.json')) for n, f in (('Desk version (three leaves, a die)', 'DESK'), ('V9 (program)', 'V9'), ('Naibbe (Natural History)', 'Naibbe_NatHist'))}
ROWS = [('join', 'Join'), ('line', 'Place in line, first glyph'), ('page2', 'Page link'), ('page_ending', 'Page shifts the ending'), ('page_kind', 'Page shifts the kind'), ('top10', 'Ten commonest vords'), ('types', 'Vord types'), ('once', 'One-off share'), ('root', 'First cut, root score'), ('length', 'Mean length')]
COL = ['#257de0', '#f47230', '#00b894']; MK = ['o', 's', 'D']; fig, ax = plt.subplots(figsize=(7.2, 6.2), dpi=160); ax.axvspan(0.5, 1.5, color='#f1f1f1', zorder=0); ax.axvline(1, color='#666666', lw=1, zorder=1)
for si, (n, s) in enumerate(S.items()):
    for ri, (k, lab) in enumerate(ROWS):
        v = [s[H]['mean'][k] / s[H]['target'][k] for H in 'BA']; y = len(ROWS) - 1 - ri + (1 - si) * 0.22
        ax.plot(v, [y, y], color=COL[si], lw=2, zorder=2, solid_capstyle='round'); ax.plot(v, [y, y], MK[si], color=COL[si], ms=7, mec='white', mew=1.2, zorder=3, label=n if ri == 0 else None)
ax.set_yticks(range(len(ROWS))); ax.set_yticklabels([lab for _, lab in ROWS][::-1], fontsize=10, color='#191919'); ax.set_xlim(-0.15, 1.75); ax.set_xlabel('build divided by manuscript (1.0 = the manuscript; grey = half to one and a half times)', fontsize=9, color='#666666')
for sp in ('top', 'right', 'left'): ax.spines[sp].set_visible(False)
ax.tick_params(axis='y', length=0); ax.tick_params(axis='x', colors='#666666', labelsize=9); ax.grid(axis='x', color='#e6e6e6', lw=0.6); ax.set_axisbelow(True)
h, l = ax.get_legend_handles_labels(); seen = {}; [seen.setdefault(b, a) for a, b in zip(h, l)]; ax.legend(seen.values(), seen.keys(), loc='upper center', bbox_to_anchor=(0.42, 1.09), ncol=3, frameon=False, fontsize=9, handletextpad=0.3, columnspacing=1.2)
ax.set_title('How close each build comes to the held-out half\n(each mark = one half scored; five draws averaged)', fontsize=11, color='#191919', pad=30, loc='left'); fig.tight_layout(); fig.savefig('out/desk/desk_rows.png'); print('saved')
