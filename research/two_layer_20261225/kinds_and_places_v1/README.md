# Kinds and Places v1: a second-generation constructed notation (T144, 26 December 2026)
An experimental way of writing, not a reading of the manuscript. Baseline v1 is untouched (`../baseline_v1`).

**Outcome.** Easier by count, carries far more, further from the manuscript. The registered success needed all three; it was not achieved.

| | Kinds and Places v1 | Baseline v1 | nearest Naibbe (refitted) |
|---|---|---|---|
| Greshko's 42 measures, held-out half, lower is nearer | 2.76 (0.15) | 1.53 (0.17) | 2.71 (0.10) |
| the same, whole book | 2.68 (0.12) | 1.53 (0.15) | 2.86 (0.09) |
| dice throws / look-ups / decisions / exceptions per 100 vords | 0 / 59 / 333 / 29 | 239 / 181 / 475 / 55 | not counted here |
| facts of 89 a separate reader got back (invented) | 19 (9); 10 (1) at low effort | 3 (0) | full text, another aim |
| Super Grammar checks held, of 25 | 7 | 19 | 5 |

- `scripts/kp.py`: the whole system, writer and reader. `scripts/g10` source to notes; `g12` to `g26` the search (about 100 variants, `work/variants.csv` holds those from round 5 on, earlier rounds are in the log); `g30` books; `g40` benchmark; `g50` steps; `g60` to `g62` unseen passages; `g70` crossed runs; `g71`, `g72` rules off and the 25 checks; `g80` labels; `g90` the pack.
- `work/`: the three orders taken from the manuscript, writing widths, the six unseen passages, the answer key (hashed before design), readers' lines, judge's marks, 20 books.
- `results/`: all tables and the printable scribe pack.
- Log: `../RESULTS_fresh_20261223.md`, entry T144, registered before each stage.
- **Not here:** the source books (ReF v1.0.2, the 1487 Gart, Breslau, Ortolf and others), as elsewhere in this folder. Paths in the scripts are those of the session; `../restore.sh` explains the layout. The passages in `work/unseen.json` are 120-word stretches from ReF v1.0.2. Word positions: Voynichese Project boxes as placed on the Yale images at voynichstats.com.
