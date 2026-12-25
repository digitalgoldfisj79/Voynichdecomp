"""T43 figure.   Usage: python3 -I s342_echo_figure.py"""
import csv, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
O = '/home/claude/out/echo_texts/'; T = [r for r in csv.reader(open(O + '2_by_text.csv'))][1:]; H = sorted([r for r in T if r[1] == 'period herbal or medical'], key=lambda r: -float(r[4]))
rows = [('K+ known answer: every page its own stock (two control texts)', (0.395 + 0.276) / 2, None, 'k'), ('build V5, kind is content (rule-based cut, five draws)', 0.230, None, 'k')]
rows += [(r[0].replace('tagged source: ', 'cleaned ').replace(' (OCR)', '') + f" ({r[3]} chunk{'s' if r[3] != '1' else ''})", float(r[4]), float(r[6]), 't') for r in H]
rows += [('MANUSCRIPT, kind of body against ending', 0.018, -0.030, 'm'), ('MANUSCRIPT, plain cut', -0.021, -0.021, 'm')]
fig, ax = plt.subplots(figsize=(9.6, 5.6), dpi=140); y = list(range(len(rows)))[::-1]; col = {'k': '#8A8F94', 't': '#2F6F8F', 'm': '#111111'}
ax.axvspan(-0.036, 0.059, color='#EFEFEF', zorder=0); ax.axvline(0, color='#999999', lw=1)
for yi, (nm, a, s, c) in zip(y, rows):
    if s is not None: ax.plot([s, a], [yi, yi], color=col[c], lw=1, alpha=0.5, zorder=1); ax.plot(s, yi, 'o', mfc='white', mec=col[c], ms=6, zorder=2)
    ax.plot(a, yi, 'o' if c != 'm' else 's', color=col[c], ms=7, zorder=3); ax.text(max(a, s if s is not None else a) + 0.012, yi, f"{a:+.3f}", va='center', fontsize=8.5, color='#333333')
ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows], fontsize=8.5); ax.set_xlim(-0.08, 0.42)
ax.set_xlabel("share of words whose opening echoes a same-ending neighbour (near, less the sheet)\nfilled: as written; hollow: the same words shuffled; grey band: the manuscript's 95% range under its own cut", fontsize=8.5)
for s in ('top', 'right', 'left'): ax.spines[s].set_visible(False)
ax.tick_params(axis='y', length=0); fig.suptitle("Does real text echo where the manuscript does not? Period herbals cut as opening + last two letters", fontsize=10.5, x=0.02, ha='left'); fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(O + 'echo_texts.png')
