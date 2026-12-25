# Scribe materials for Baseline v1 (T130, 25 December 2026)

A printable set to write Voynich-like text by hand with two dice, using the Baseline v1 rules (../baseline_v1). 28 A4 pages: rules (1-2), worked example (3), a period German passage per section written by the rules beside real ZL3b lines (4-8), word list and dice tables for each of the nine sections (9-27), throw log (28).

- `Scribe_materials_Baseline_v1.pdf`: the set as printed.
- `RULES_PRINTED.md`: the rules exactly as on pages 1-2.
- `canvas_project/`: the same pages as Design artboards (.dc.html) and canvas.json.
- `data/`: the printed tables (`t130_print_SEC.json`, half 0: tables counted on half 1, writing half-0 folios), the passages with every throw (`t130_passages.json`), the glosses (`t130_gloss.json`).
- `scripts/`: `t130_scribe.py` (a scribe written from the printed rules only), `t130_check.py` (fed build11's dice by place: 570 page runs, 95,645 vords, 0 different; `T130_printed_rules_check.csv`), `t130_log.js` (makes the engine log, 6.8 MB, not kept here: rerun it), `t130_passages.py`, `t130_confirm.js` (build11 writes the same passage lines from the same dice), `t130_print.py`, `t130_make.py` (pages and PDF; every entry from the data, 4,112 entries read back from the pages, 0 wrong).

Not checked: 46 of 203 glosses are new; the English of the passages has not been read by a German reader; nobody has yet worked the sheets by hand.
